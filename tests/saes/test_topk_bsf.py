from copy import deepcopy
from pathlib import Path

import pytest
import torch

from sae_lens.config import SAETrainerConfig
from sae_lens.saes.sae import SAE, TrainStepInput
from sae_lens.saes.topk_bsf import (
    TopKBSF,
    TopKBSFConfig,
    TopKTrainingBSF,
    TopKTrainingBSFConfig,
    topk_block_mask,
)
from sae_lens.training.sae_trainer import SAETrainer
from tests.helpers import (
    assert_close,
    assert_not_close,
    build_topk_bsf_training_cfg,
    random_params,
)


def _identity_topk_bsf(k: int, d: int, block_size: int) -> TopKBSF:
    sae = TopKBSF(
        TopKBSFConfig(
            d_in=d, d_sae=d, block_size=block_size, k=k, apply_b_dec_to_input=False
        )
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(d)
        sae.W_dec.data = torch.eye(d)
    return sae


def _identity_topk_training_bsf(k: int, d: int, block_size: int) -> TopKTrainingBSF:
    sae = TopKTrainingBSF(
        build_topk_bsf_training_cfg(
            d_in=d,
            d_sae=d,
            block_size=block_size,
            k=k,
            rescale_acts_by_decoder_norm=False,
        )
    )
    with torch.no_grad():
        sae.W_enc.data = torch.eye(d)
        sae.W_dec.data = torch.eye(d)
    return sae


@pytest.mark.parametrize("config_class", [TopKBSFConfig, TopKTrainingBSFConfig])
@pytest.mark.parametrize("block_size", [0, 3])
def test_TopKBSF_configs_reject_d_sae_that_is_not_a_multiple_of_block_size(
    config_class: type[TopKBSFConfig | TopKTrainingBSFConfig], block_size: int
):
    with pytest.raises(ValueError, match="multiple of block_size"):
        config_class(d_in=4, d_sae=8, block_size=block_size)


@pytest.mark.parametrize("config_class", [TopKBSFConfig, TopKTrainingBSFConfig])
def test_TopKBSF_configs_reject_k_greater_than_the_number_of_blocks(
    config_class: type[TopKBSFConfig | TopKTrainingBSFConfig],
):
    with pytest.raises(ValueError, match="number of blocks"):
        config_class(d_in=4, d_sae=8, block_size=4, k=3)


def test_TopKBSF_keeps_every_block_when_k_equals_the_number_of_blocks():
    sae = _identity_topk_bsf(k=2, d=8, block_size=4)
    x = torch.randn(5, 8)
    assert_close(sae.encode(x), x)


def test_TopKBSF_get_W_dec_norm_gives_each_latent_the_frobenius_norm_of_its_block():
    sae = TopKBSF(TopKBSFConfig(d_in=2, d_sae=4, block_size=2, k=1))
    sae.W_dec.data = torch.tensor([[3.0, 0.0], [0.0, 4.0], [1.0, 0.0], [0.0, 0.0]])

    assert_close(sae.get_W_dec_norm(), torch.tensor([5.0, 5.0, 1.0, 1.0]))


def test_topk_block_mask_selects_the_k_largest_blocks_of_each_sample():
    block_norms = torch.tensor([[1.0, 5.0, 3.0, 2.0], [4.0, 0.5, 0.1, 6.0]])
    expected = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    assert topk_block_mask(block_norms, k=2).equal(expected)


def test_TopKBSF_selects_blocks_by_block_norm_and_keeps_signed_values():
    sae = _identity_topk_bsf(k=1, d=6, block_size=2)
    # With identity weights, hidden_pre == x. In the first row the largest latent
    # (3.0) is in block 0, but block 1 has the largest norm (3.2), so block 1 wins
    # and keeps its negative value. In the second row block 0 wins with norm 4.1.
    x = torch.tensor(
        [[3.0, 0.0, -2.0, 2.5, 0.1, -0.1], [-4.0, 1.0, 2.0, 2.0, 0.0, 3.0]]
    )
    expected = torch.tensor(
        [[0.0, 0.0, -2.0, 2.5, 0.0, 0.0], [-4.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    )
    assert sae.encode(x).equal(expected)
    assert sae(x).equal(expected)


def test_TopKBSF_keeps_exactly_the_k_largest_whole_blocks_on_random_inputs():
    sae = _identity_topk_bsf(k=3, d=64, block_size=4)
    x = torch.randn(500, 64)

    acts = sae.encode(x)

    expected_blocks = x.reshape(500, 16, 4).norm(dim=-1).topk(3, dim=-1).indices
    expected_mask = torch.zeros(500, 16).scatter_(-1, expected_blocks, 1.0)
    assert acts.equal(x * expected_mask.repeat_interleave(4, dim=-1))
    # signs are kept, so about half of the active latents are negative
    negative_fraction = (acts < 0).sum() / (acts != 0).sum()
    assert negative_fraction.item() == pytest.approx(0.5, abs=0.05)


def test_TopKTrainingBSF_aux_loss_reconstructs_the_residual_with_the_top_dead_blocks():
    # d_in = 8 and block_size = 2 give k_aux = d_in // 2 // block_size = 2 blocks
    sae = _identity_topk_training_bsf(k=1, d=8, block_size=2)
    # block norms are 1, 2, 5 and 0.5. Block 2 is active, so the residual is
    # x outside block 2. Blocks 0, 1 and 3 are dead, and the top 2 of them by norm,
    # blocks 1 and 0, reconstruct the residual, missing only block 3's 0.5.
    x = torch.tensor([[1.0, 0.0, 0.0, 2.0, 3.0, 4.0, 0.0, 0.5]])
    dead_neuron_mask = torch.tensor([True, True, True, True, False, False, True, True])

    output = sae.training_forward_pass(
        TrainStepInput(
            sae_in=x,
            coefficients={},
            dead_neuron_mask=dead_neuron_mask,
            n_training_steps=0,
            is_logging_step=False,
        )
    )

    assert output.feature_acts.equal(
        torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]])
    )
    assert output.losses["auxiliary_reconstruction_loss"].item() == pytest.approx(0.25)


def test_TopKTrainingBSF_aux_loss_is_zero_without_dead_blocks():
    sae = _identity_topk_training_bsf(k=1, d=8, block_size=2)
    # latent 0 is dead but latent 1 in the same block is not, so no block is dead
    dead_neuron_mask = torch.zeros(8, dtype=torch.bool)
    dead_neuron_mask[0] = True

    output = sae.training_forward_pass(
        TrainStepInput(
            sae_in=torch.randn(4, 8),
            coefficients={},
            dead_neuron_mask=dead_neuron_mask,
            n_training_steps=0,
            is_logging_step=False,
        )
    )

    assert output.losses["auxiliary_reconstruction_loss"].item() == 0.0


@torch.no_grad()
def test_TopKTrainingBSF_rescale_acts_by_decoder_norm_is_invariant_to_rescaling_blocks():
    sae = TopKTrainingBSF(build_topk_bsf_training_cfg(d_in=16, d_sae=64))
    random_params(sae)
    sae.W_enc.data -= 0.5
    x = torch.randn(50, 16)
    acts = sae.encode(x)
    out = sae(x)

    # moving a scale from a block's encoder to its decoder doesn't change the BSF
    rescaled_block = deepcopy(sae)
    rescaled_block.W_dec.data[:4] *= 10.0
    rescaled_block.W_enc.data[:, :4] /= 10.0
    rescaled_block.b_enc.data[:4] /= 10.0
    assert_close(rescaled_block.encode(x), acts, atol=1e-5)
    assert_close(rescaled_block(x), out, atol=1e-5)

    # doing the same for one latent changes the relative norms inside its block
    rescaled_latent = deepcopy(sae)
    rescaled_latent.W_dec.data[0] *= 10.0
    rescaled_latent.W_enc.data[:, 0] /= 10.0
    rescaled_latent.b_enc.data[0] /= 10.0
    assert_not_close(rescaled_latent(x), out)


@torch.no_grad()
def test_TopKTrainingBSF_fold_W_dec_norm_leaves_outputs_unchanged():
    sae = TopKTrainingBSF(build_topk_bsf_training_cfg(d_in=16, d_sae=64))
    random_params(sae)
    sae.W_enc.data -= 0.5
    x = torch.randn(50, 16)
    acts = sae.encode(x)
    out = sae(x)

    sae.fold_W_dec_norm()

    assert_close(sae.W_dec.unflatten(0, (16, 4)).norm(dim=(1, 2)), torch.ones(16))
    assert_close(sae.encode(x), acts, atol=1e-5)
    assert_close(sae(x), out, atol=1e-5)


def test_TopKTrainingBSF_fold_W_dec_norm_requires_rescale_acts_by_decoder_norm():
    sae = TopKTrainingBSF(
        build_topk_bsf_training_cfg(rescale_acts_by_decoder_norm=False)
    )
    with pytest.raises(NotImplementedError):
        sae.fold_W_dec_norm()


@pytest.mark.parametrize("rescale_acts_by_decoder_norm", [True, False])
def test_TopKTrainingBSF_save_inference_model_loads_as_TopKBSF_with_same_outputs(
    tmp_path: Path, rescale_acts_by_decoder_norm: bool
):
    sae = TopKTrainingBSF(
        build_topk_bsf_training_cfg(
            d_in=16,
            d_sae=64,
            rescale_acts_by_decoder_norm=rescale_acts_by_decoder_norm,
        )
    )
    random_params(sae)
    sae.W_enc.data -= 0.5
    x = torch.randn(50, 16)

    sae.save_inference_model(tmp_path)
    loaded = SAE.load_from_disk(tmp_path)

    assert isinstance(loaded, TopKBSF)
    assert loaded.cfg.block_size == 4
    assert loaded.cfg.k == 4
    if rescale_acts_by_decoder_norm:
        # the block decoder norms are folded into the saved weights
        assert_close(
            loaded.W_dec.unflatten(0, (16, 4)).norm(dim=(1, 2)), torch.ones(16)
        )
    assert_close(loaded.encode(x), sae.encode(x), atol=1e-5)
    assert_close(loaded(x), sae(x), atol=1e-5)


def test_TopKTrainingBSF_trains_with_SAETrainer_and_reduces_mse():
    sae = TopKTrainingBSF(
        build_topk_bsf_training_cfg(d_in=8, d_sae=32, block_size=4, k=2)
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
            # short enough that blocks get marked dead and the aux loss is used
            dead_feature_window=5,
        ),
        sae=sae,
        data_provider=iter(lambda: torch.randn(32, 8), None),
    )

    trained = trainer.fit()

    mse_after = (trained(x_eval) - x_eval).pow(2).sum(dim=-1).mean().item()
    assert mse_after < 0.5 * mse_before
    assert ((trained.encode(x_eval) != 0).sum(dim=-1) == 8).all()
