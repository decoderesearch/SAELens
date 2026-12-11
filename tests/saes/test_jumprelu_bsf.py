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
)
from sae_lens.saes.sae import SAE, TrainStepInput
from sae_lens.training.sae_trainer import SAETrainer
from tests.helpers import (
    assert_close,
    build_jumprelu_bsf_cfg,
    build_jumprelu_bsf_training_cfg,
    random_params,
)


def _identity_jumprelu_training_bsf(d: int, **kwargs: Any) -> JumpReLUTrainingBSF:
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(d_in=d, d_sae=d, block_size=2, **kwargs)
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(d)
        sae.W_dec.data = torch.eye(d)
    return sae


def _train_step_input(
    sae_in: torch.Tensor, dead_neuron_mask: torch.Tensor | None = None
) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={"l0": 1.0},
        dead_neuron_mask=dead_neuron_mask,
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
    sae = _identity_jumprelu_training_bsf(
        d=4, jumprelu_bandwidth=0.2, jumprelu_init_threshold=1.0
    )
    # block 0 has norm 1.05, inside the STE window around its threshold of 1, and
    # block 1 has norm 3, outside its window
    x = torch.tensor([[0.63, 0.84, 3.0, 0.0]])
    feature_acts, hidden_pre = sae.encode_with_hidden_pre(x)

    losses = sae.calculate_aux_loss(
        _train_step_input(x), feature_acts, hidden_pre, sae(x)
    )
    losses["l0_loss"].backward()

    assert losses["l0_loss"].item() == pytest.approx(2.0)
    assert sae.threshold.grad is not None
    # d(l0)/d(threshold) = -1 / bandwidth inside the window: gradient descent
    # raises the threshold, which turns the block off
    assert_close(sae.threshold.grad, torch.tensor([-5.0, 0.0]))


def test_JumpReLUTrainingBSF_mse_loss_lowers_the_threshold_of_a_useful_inactive_block():
    sae = _identity_jumprelu_training_bsf(
        d=4,
        jumprelu_bandwidth=0.2,
        jumprelu_init_threshold=1.0,
        l0_coefficient=0.0,
    )
    # block 0 has norm 0.96, just below its threshold, so it is off and its input
    # is left unreconstructed. Block 1 has norm 3 and reconstructs its input exactly.
    x = torch.tensor([[0.6, 0.75, 3.0, 0.0]])

    output = sae.training_forward_pass(_train_step_input(x))
    output.losses["mse_loss"].backward()

    assert output.feature_acts.equal(torch.tensor([[0.0, 0.0, 3.0, 0.0]]))
    assert sae.threshold.grad is not None
    # d(mse)/d(gate) = -2 * ||x_0||^2, so d(mse)/d(threshold) = 2 * ||x_0||^2 / bandwidth
    # and gradient descent lowers the threshold, which turns the block on
    expected_grad = 2 * (0.6**2 + 0.75**2) / 0.2
    assert_close(sae.threshold.grad, torch.tensor([expected_grad, 0.0]))


def test_JumpReLUTrainingBSF_tanh_loss_charges_block_norm_times_block_decoder_norm():
    sae = _identity_jumprelu_training_bsf(
        d=4,
        jumprelu_sparsity_loss_mode="tanh",
        jumprelu_tanh_scale=0.5,
        jumprelu_init_threshold=0.0,
    )
    sae.W_dec.data[2:] *= 2.0
    x = torch.tensor([[0.3, -0.4, 0.6, 0.8]])

    output = sae.training_forward_pass(_train_step_input(x))

    # block norms are 0.5 and 1, block decoder Frobenius norms are sqrt(2) and 2 sqrt(2)
    expected = math.tanh(0.5 * 0.5 * 2**0.5) + math.tanh(0.5 * 1.0 * 2 * 2**0.5)
    assert output.losses["l0_loss"].item() == pytest.approx(expected)


def test_JumpReLUTrainingBSF_pre_act_loss_pushes_dead_blocks_towards_threshold():
    sae = _identity_jumprelu_training_bsf(
        d=6, jumprelu_init_threshold=2.0, pre_act_loss_coefficient=0.1
    )
    # block norms are 0.5, 1 and 3. Blocks 0 and 2 are dead, and block 2 is above
    # its threshold, so only block 0 contributes (2 - 0.5) * sqrt(2).
    x = torch.tensor([[0.3, 0.4, 0.6, 0.8, 3.0, 0.0]])
    dead_neuron_mask = torch.tensor([True, True, False, False, True, True])

    output = sae.training_forward_pass(_train_step_input(x, dead_neuron_mask))

    expected = 0.1 * (2.0 - 0.5) * 2**0.5
    assert output.losses["pre_act_loss"].item() == pytest.approx(expected)


def test_JumpReLUTrainingBSF_quadratic_loss_counts_active_blocks():
    sae = _identity_jumprelu_training_bsf(
        d=6,
        jumprelu_sparsity_loss_mode="quadratic",
        target_l0=1.0,
        jumprelu_init_threshold=0.1,
    )
    # all 3 blocks fire, 2 more than the target
    x = torch.tensor([[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]])

    output = sae.training_forward_pass(_train_step_input(x))

    assert output.losses["l0_loss"].item() == pytest.approx(2 / 1.0 * (3 - 1) ** 2)


@pytest.mark.parametrize("target_l0", [None, 0.0, 65.0])
def test_JumpReLUTrainingBSFConfig_quadratic_mode_needs_a_target_l0_within_n_blocks(
    target_l0: float | None,
):
    with pytest.raises(ValueError, match="target_l0"):
        JumpReLUTrainingBSFConfig(
            d_in=8,
            d_sae=256,
            block_size=4,
            jumprelu_sparsity_loss_mode="quadratic",
            target_l0=target_l0,
        )


def test_JumpReLUTrainingBSF_keeps_threshold_in_float32():
    sae = JumpReLUTrainingBSF(build_jumprelu_bsf_training_cfg(dtype="bfloat16"))
    assert sae.threshold.dtype == torch.float32
    sae.to(torch.float16)
    assert sae.threshold.dtype == torch.float32


def test_JumpReLUTrainingBSF_trains_with_SAETrainer_and_saves_as_JumpReLUBSF(
    tmp_path: Path,
):
    sae = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(
            d_in=8,
            d_sae=32,
            block_size=4,
            jumprelu_sparsity_loss_mode="tanh",
            jumprelu_init_threshold=0.1,
            jumprelu_bandwidth=0.5,
            l0_coefficient=0.1,
            pre_act_loss_coefficient=1e-3,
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
