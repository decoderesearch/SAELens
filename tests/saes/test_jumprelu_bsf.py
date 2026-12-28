import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.saes.jumprelu_bsf import (
    JumpReLUBSF,
    JumpReLUBSFConfig,
    JumpReLUTrainingBSF,
    JumpReLUTrainingBSFConfig,
    _ste_kernel,
)
from sae_lens.saes.sae import SAE, TrainStepInput
from sae_lens.training.sae_trainer import SAETrainer
from tests.helpers import (
    assert_close,
    build_jumprelu_bsf_cfg,
    build_jumprelu_bsf_training_cfg,
    random_params,
)


def _identity_jumprelu_training_bsf(
    d: int, threshold: float, **kwargs: Any
) -> JumpReLUTrainingBSF:
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(d_in=d, d_sae=d, block_size=2, **kwargs)
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(d)
        sae.W_dec.data = torch.eye(d)
        sae.threshold.data.fill_(threshold)
        # marks the thresholds as set, and makes the bandwidth jumprelu_bandwidth
        sae.block_norm_std.fill_(1.0)
    return sae


def _gaussian_kernel(x: float, bandwidth: float) -> float:
    std = bandwidth / 2
    return math.exp(-0.5 * (x / std) ** 2) / (std * math.sqrt(2 * math.pi))


def _train_step_input(sae_in: torch.Tensor) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={"l0": 1.0},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


@pytest.mark.parametrize("config_class", [JumpReLUBSFConfig, JumpReLUTrainingBSFConfig])
@pytest.mark.parametrize("block_size", [0, 3])
def test_JumpReLUBSF_configs_reject_d_sae_that_is_not_a_multiple_of_block_size(
    config_class: type[JumpReLUBSFConfig | JumpReLUTrainingBSFConfig],
    block_size: int,
):
    with pytest.raises(ValueError, match="multiple of block_size"):
        config_class(d_in=4, d_sae=8, block_size=block_size)


@torch.no_grad()
def test_JumpReLUBSF_fold_W_dec_norm_normalizes_blocks_not_latents_and_keeps_outputs():
    bsf = JumpReLUBSF(build_jumprelu_bsf_cfg(d_in=16, d_sae=64, block_size=4))
    random_params(bsf)
    # random_params makes every pre-activation positive and large, so center the
    # encoder and use thresholds near the block norms to get a mix of active blocks
    bsf.W_enc.data -= 0.5
    bsf.threshold.data = torch.rand(16) * 4
    x = torch.randn(100, 16)
    acts = bsf.encode(x)
    out = bsf(x)
    active = acts != 0
    assert 0.1 < active.float().mean() < 0.9

    folded = deepcopy(bsf)
    folded.fold_W_dec_norm()

    assert_close(folded.W_dec.unflatten(0, (16, 4)).norm(dim=(1, 2)), torch.ones(16))
    # rows inside a block keep their relative norms, so they are not all unit norm
    assert (folded.W_dec.norm(dim=-1) - 1).abs().max() > 0.1
    block_norms = bsf.W_dec.unflatten(0, (16, 4)).norm(dim=(1, 2))
    assert_close(folded.encode(x), acts * block_norms.repeat_interleave(4), atol=1e-5)
    assert_close(folded(x), out, atol=1e-5)

    # folding each latent separately would change which blocks fire
    per_latent_folded = deepcopy(bsf)
    row_norms = bsf.W_dec.norm(dim=-1)
    per_latent_folded.W_dec.data /= row_norms.unsqueeze(1)
    per_latent_folded.W_enc.data *= row_norms
    per_latent_folded.b_enc.data *= row_norms
    assert not torch.equal(per_latent_folded.encode(x) != 0, active)


def test_JumpReLUBSF_gates_blocks_by_block_norm_and_keeps_signed_values():
    sae = JumpReLUBSF(
        build_jumprelu_bsf_cfg(
            d_in=6, d_sae=6, block_size=2, apply_b_dec_to_input=False
        )
    )
    sae.W_enc.data = torch.eye(6)
    sae.W_dec.data = torch.eye(6)
    sae.threshold.data = torch.tensor([1.0, 3.0, 0.5])
    # Block 0 has norm 1.08 > 1, so it fires although each of its latents is below
    # its threshold. Block 1 has norm 2.83 < 3 and block 2 has norm 0.42 < 0.5.
    x = torch.tensor([[0.6, -0.9, 2.0, -2.0, 0.3, 0.3]])
    expected = torch.tensor([[0.6, -0.9, 0.0, 0.0, 0.0, 0.0]])

    assert sae.encode(x).equal(expected)
    assert sae(x).equal(expected)


def test_JumpReLUTrainingBSF_step_l0_loss_raises_the_threshold_of_blocks_near_it():
    sae = _identity_jumprelu_training_bsf(d=4, threshold=1.0, jumprelu_bandwidth=0.2)
    # block 0 has norm 1.05, close to its threshold of 1, and block 1 has norm 3,
    # far from it
    x = torch.tensor([[0.63, 0.84, 3.0, 0.0]], requires_grad=True)
    feature_acts, hidden_pre = sae.encode_with_hidden_pre(x)

    losses = sae.calculate_aux_loss(
        _train_step_input(x), feature_acts, hidden_pre, sae(x)
    )
    losses["l0_loss"].backward()

    assert losses["l0_loss"].item() == pytest.approx(2.0)
    kernel = _gaussian_kernel(0.05, 0.2)
    assert sae.threshold.grad is not None
    # gradient descent raises the threshold, which turns the block off
    assert_close(sae.threshold.grad, torch.tensor([-kernel, 0.0]))
    # and, with jumprelu_ste_to_input, shrinks the block's pre-activations
    assert x.grad is not None
    assert_close(x.grad, torch.tensor([[0.63, 0.84, 0.0, 0.0]]) * kernel / 1.05)


def test_JumpReLUTrainingBSF_rectangle_kernel_gives_threshold_gradient_inside_window():
    sae = _identity_jumprelu_training_bsf(
        d=4, threshold=1.0, jumprelu_bandwidth=0.2, jumprelu_kernel="rectangle"
    )
    # block 0 has norm 1.05, inside the window |norm - 1| < 0.1, and block 1 has
    # norm 3, outside it
    x = torch.tensor([[0.63, 0.84, 3.0, 0.0]], requires_grad=True)
    feature_acts, hidden_pre = sae.encode_with_hidden_pre(x)

    losses = sae.calculate_aux_loss(
        _train_step_input(x), feature_acts, hidden_pre, sae(x)
    )
    losses["l0_loss"].backward()

    assert sae.threshold.grad is not None
    assert_close(sae.threshold.grad, torch.tensor([-1 / 0.2, 0.0]))
    assert x.grad is not None
    assert_close(x.grad, torch.tensor([[0.63, 0.84, 0.0, 0.0]]) / (0.2 * 1.05))


@pytest.mark.parametrize(
    ("scale_by_std", "expected_bandwidth"), [(True, 0.2 * 5.0), (False, 0.2)]
)
def test_JumpReLUTrainingBSF_bandwidth_scales_by_running_std_only_when_enabled(
    scale_by_std: bool, expected_bandwidth: float
):
    sae = _identity_jumprelu_training_bsf(
        d=4,
        threshold=1.0,
        jumprelu_bandwidth=0.2,
        jumprelu_bandwidth_scale_by_std=scale_by_std,
    )
    with torch.no_grad():
        sae.block_norm_std.fill_(5.0)
    x = torch.tensor([[0.63, 0.84, 3.0, 0.0]])
    feature_acts, hidden_pre = sae.encode_with_hidden_pre(x)

    losses = sae.calculate_aux_loss(
        _train_step_input(x), feature_acts, hidden_pre, sae(x)
    )
    losses["l0_loss"].backward()

    assert sae.threshold.grad is not None
    assert sae.threshold.grad[0].item() == pytest.approx(
        -_gaussian_kernel(0.05, expected_bandwidth)
    )


@pytest.mark.parametrize("kernel", ["gaussian", "rectangle"])
def test_JumpReLUTrainingBSF_ste_kernels_have_unit_area(kernel: str):
    x = torch.linspace(-5, 5, 200_001, dtype=torch.float64)
    values = _ste_kernel(x, torch.tensor(0.7, dtype=torch.float64), kernel)
    assert torch.trapezoid(values, x).item() == pytest.approx(1.0, rel=1e-3)


def test_JumpReLUTrainingBSF_gaussian_kernel_has_std_of_half_the_bandwidth():
    x = torch.linspace(-5, 5, 200_001, dtype=torch.float64)
    values = _ste_kernel(x, torch.tensor(0.7, dtype=torch.float64), "gaussian")
    variance = torch.trapezoid(values * x**2, x).item()
    assert variance == pytest.approx(0.35**2, rel=1e-3)


def test_JumpReLUTrainingBSFConfig_rejects_unknown_kernel():
    with pytest.raises(ValueError, match="jumprelu_kernel"):
        JumpReLUTrainingBSFConfig(
            d_in=4,
            d_sae=8,
            block_size=2,
            jumprelu_kernel="triangle",  # type: ignore[arg-type]
        )


def test_JumpReLUTrainingBSF_mse_loss_lowers_the_threshold_of_a_useful_inactive_block():
    sae = _identity_jumprelu_training_bsf(
        d=4, threshold=1.0, jumprelu_bandwidth=0.2, l0_coefficient=0.0
    )
    # block 0 has norm 0.96, just below its threshold, so it is off and its input
    # is left unreconstructed. Block 1 has norm 3 and reconstructs its input exactly.
    x = torch.tensor([[0.6, 0.75, 3.0, 0.0]])

    output = sae.training_forward_pass(_train_step_input(x))
    output.losses["mse_loss"].backward()

    assert output.feature_acts.equal(torch.tensor([[0.0, 0.0, 3.0, 0.0]]))
    assert sae.threshold.grad is not None
    # d(mse)/d(gate) = -2 * ||x_0||^2, so gradient descent lowers the threshold,
    # which turns the block on
    norm = math.hypot(0.6, 0.75)
    expected_grad = 2 * norm**2 * _gaussian_kernel(norm - 1.0, 0.2)
    assert_close(sae.threshold.grad, torch.tensor([expected_grad, 0.0]))


def test_JumpReLUTrainingBSF_sets_thresholds_from_the_first_batch_without_outliers():
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(
            d_in=4, d_sae=4, block_size=2, jumprelu_init_l0=1.0
        )
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(4)
        sae.W_dec.data = torch.eye(4)
    # block norms (1.0, 0.3), (0.5, 0.9), (0.7, 0.4) and (0.2, 1.0), plus an outlier
    # sample with block norms (50, 50) and over twice the median sample norm
    x = torch.tensor(
        [
            [0.6, 0.8, 0.0, 0.3],
            [0.0, 0.5, 0.0, 0.9],
            [0.7, 0.0, 0.4, 0.0],
            [0.0, 0.2, 0.6, 0.8],
            [30.0, 40.0, 30.0, 40.0],
        ]
    )
    block_norms_std = torch.tensor(
        [1.0, 0.3, 0.5, 0.9, 0.7, 0.4, 0.2, 1.0, 50.0, 50.0]
    ).std()

    sae.training_forward_pass(_train_step_input(x))

    # 4 of the 8 block norms of the typical samples exceed 0.5, so 1 block is active
    # per sample. Counting the outlier sample would give a threshold of 0.7.
    assert_close(sae.threshold, torch.tensor([0.5, 0.5]))
    assert sae.block_norm_std.item() == pytest.approx(block_norms_std.item())

    # later batches keep the thresholds and update the running std
    sae.training_forward_pass(_train_step_input(2 * x))

    assert_close(sae.threshold, torch.tensor([0.5, 0.5]))
    assert sae.block_norm_std.item() == pytest.approx(1.01 * block_norms_std.item())


def test_JumpReLUTrainingBSF_keeps_init_threshold_when_init_l0_is_none():
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(
            d_in=4,
            d_sae=4,
            block_size=2,
            jumprelu_init_l0=None,
            jumprelu_init_threshold=0.3,
        )
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(4)
        sae.W_dec.data = torch.eye(4)
    assert_close(sae.threshold, torch.tensor([0.3, 0.3]))
    # block norms (1.0, 0.3) and (0.5, 0.9)
    x = torch.tensor([[0.6, 0.8, 0.0, 0.3], [0.0, 0.5, 0.0, 0.9]])

    sae.training_forward_pass(_train_step_input(x))

    # the first batch starts the running std but leaves the thresholds alone
    assert_close(sae.threshold, torch.tensor([0.3, 0.3]))
    block_norms_std = torch.tensor([1.0, 0.3, 0.5, 0.9]).std()
    assert sae.block_norm_std.item() == pytest.approx(block_norms_std.item())


def test_JumpReLUTrainingBSFConfig_disables_init_l0_by_default():
    cfg = JumpReLUTrainingBSFConfig(d_in=16, d_sae=32, block_size=4)
    assert cfg.jumprelu_init_l0 is None
    sae = JumpReLUTrainingBSF(cfg)
    assert_close(sae.threshold, torch.full((8,), cfg.jumprelu_init_threshold))


def test_JumpReLUTrainingBSF_initializes_decoder_rows_to_unit_norm_by_default():
    sae = JumpReLUTrainingBSF(
        JumpReLUTrainingBSFConfig(d_in=16, d_sae=32, block_size=4)
    )
    torch.testing.assert_close(sae.W_dec.norm(dim=-1), torch.ones(32))


def test_JumpReLUTrainingBSF_keeps_threshold_in_float32():
    sae = JumpReLUTrainingBSF(build_jumprelu_bsf_training_cfg(dtype="bfloat16"))
    assert sae.threshold.dtype == torch.float32
    assert sae.block_norm_std.dtype == torch.float32
    sae.to(torch.float16)
    assert sae.threshold.dtype == torch.float32
    assert sae.block_norm_std.dtype == torch.float32


def test_JumpReLUTrainingBSF_trains_with_SAETrainer_and_saves_as_JumpReLUBSF(
    tmp_path: Path,
):
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(
            d_in=8,
            d_sae=32,
            block_size=4,
            jumprelu_init_l0=2.0,
            l0_coefficient=0.1,
        )
    )
    x_eval = torch.randn(256, 8)
    mse_before = (sae(x_eval) - x_eval).pow(2).sum(dim=-1).mean().item()
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=32 * 50,
            train_batch_size_samples=32,
            lr=1e-2,
            lr_end=1e-2,
            device="cpu",
            dead_feature_window=5,
        ),
        sae=sae,
        data_provider=iter(lambda: torch.randn(32, 8), None),
    )

    trained = trainer.fit()

    mse_after = (trained(x_eval) - x_eval).pow(2).sum(dim=-1).mean().item()
    assert mse_after < 0.5 * mse_before
    assert (trained.threshold.detach() >= 0).all()

    trained.save_inference_model(tmp_path)
    loaded = SAE.load_from_disk(tmp_path)
    assert isinstance(loaded, JumpReLUBSF)
    assert_close(loaded.encode(x_eval), trained.encode(x_eval), atol=1e-6)
    assert_close(loaded(x_eval), trained(x_eval), atol=1e-6)
