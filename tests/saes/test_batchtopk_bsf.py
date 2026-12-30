from pathlib import Path

import pytest
import torch

from sae_lens.saes.batchtopk_bsf import BatchTopKTrainingBSF, batch_topk_block_mask
from sae_lens.saes.jumprelu_bsf import JumpReLUBSF
from sae_lens.saes.sae import SAE, TrainStepInput
from tests.helpers import (
    assert_close,
    build_batchtopk_bsf_training_cfg,
    random_params,
)


def _train_step_input(sae_in: torch.Tensor) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


def test_batch_topk_block_mask_selects_the_largest_blocks_across_the_batch():
    # the 4 largest of all block norms (k=2 * 2 samples) are all in the first row
    block_norms = torch.tensor([[5.0, 4.0, 3.0, 6.0], [1.0, 2.0, 0.5, 0.0]])
    expected = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert batch_topk_block_mask(block_norms, k=2).equal(expected)


@pytest.mark.parametrize("k", [3, 2.5])
def test_batch_topk_block_mask_selects_exactly_k_times_batch_size_blocks(k: float):
    block_norms = torch.rand(50, 16)

    mask = batch_topk_block_mask(block_norms, k=k)

    assert mask.sum().item() == round(k * 50)
    assert block_norms[mask == 1].min() > block_norms[mask == 0].max()


@pytest.mark.parametrize(
    ("k", "num_samples", "expected_active"),
    [
        (2.3, 100, 230),  # 2.3 * 100 is 229.99999999999997 in floating point
        (0.29, 100, 29),  # 0.29 * 100 is 28.999999999999996 in floating point
        (2.7, 1, 3),
        (2.3, 1, 2),
    ],
)
def test_batch_topk_block_mask_keeps_the_closest_number_of_blocks_to_k_per_sample(
    k: float, num_samples: int, expected_active: int
):
    block_norms = torch.rand(num_samples, 16)
    assert batch_topk_block_mask(block_norms, k=k).sum().item() == expected_active


def test_BatchTopKTrainingBSF_encode_keeps_k_whole_blocks_per_sample_on_average():
    sae = BatchTopKTrainingBSF(
        build_batchtopk_bsf_training_cfg(
            d_in=64, d_sae=64, block_size=4, k=3, rescale_acts_by_decoder_norm=False
        )
    )
    sae.W_enc.data = torch.eye(64)
    sae.W_dec.data = torch.eye(64)
    x = torch.randn(100, 64)

    acts = sae.encode(x)

    block_norms = x.reshape(100, 16, 4).norm(dim=-1)
    expected_mask = (
        block_norms >= block_norms.flatten().topk(300).values.min()
    ).float()
    assert expected_mask.sum() == 300
    assert acts.equal(x * expected_mask.repeat_interleave(4, dim=-1))


def test_BatchTopKTrainingBSF_threshold_tracks_the_smallest_active_block_norm():
    sae = BatchTopKTrainingBSF(
        build_batchtopk_bsf_training_cfg(d_in=16, d_sae=64, topk_threshold_lr=0.5)
    )
    random_params(sae)
    sae.topk_threshold.fill_(0.0)
    sae_in = torch.randn(20, 16)

    output = sae.training_forward_pass(_train_step_input(sae_in))

    block_norms = output.feature_acts.unflatten(-1, (-1, 4)).norm(dim=-1)
    min_active_norm = block_norms[block_norms > 0].min().item()
    assert sae.topk_threshold.item() == pytest.approx(0.5 * min_active_norm)


@pytest.mark.parametrize("rescale_acts_by_decoder_norm", [True, False])
def test_BatchTopKTrainingBSF_saves_as_a_JumpReLUBSF_that_matches_the_batch_topk(
    tmp_path: Path, rescale_acts_by_decoder_norm: bool
):
    sae = BatchTopKTrainingBSF(
        build_batchtopk_bsf_training_cfg(
            d_in=16,
            d_sae=64,
            rescale_acts_by_decoder_norm=rescale_acts_by_decoder_norm,
        )
    )
    random_params(sae)
    sae.W_enc.data -= 0.5
    x = torch.randn(50, 16)
    acts = sae.encode(x)
    # put the threshold between the smallest selected and the largest unselected
    # block norm, so a JumpReLU BSF with this threshold makes the same selection
    _, hidden_pre = sae.encode_with_hidden_pre(x)
    block_norms = hidden_pre.unflatten(-1, (-1, 4)).norm(dim=-1).detach()
    selected = acts.unflatten(-1, (-1, 4)).norm(dim=-1) > 0
    sae.topk_threshold.fill_(
        (block_norms[selected].min() + block_norms[~selected].max()).item() / 2
    )

    sae.save_inference_model(tmp_path)
    loaded = SAE.load_from_disk(tmp_path)

    assert isinstance(loaded, JumpReLUBSF)
    assert loaded.threshold.shape == (16,)
    assert_close(loaded.encode(x), acts, atol=1e-5)
    assert_close(loaded(x), sae(x), atol=1e-5)


def test_BatchTopKTrainingBSFConfig_rejects_k_greater_than_the_number_of_blocks():
    with pytest.raises(ValueError, match="number of blocks"):
        build_batchtopk_bsf_training_cfg(d_in=4, d_sae=8, block_size=4, k=2.5)
