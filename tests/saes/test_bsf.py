from copy import deepcopy

import pytest
import torch

from sae_lens.saes.jumprelu_bsf import (
    JumpReLUBSF,
    JumpReLUTrainingBSF,
    JumpReLUTrainingBSFConfig,
)
from sae_lens.saes.topk_bsf import TopKBSFConfig
from tests.helpers import (
    assert_close,
    build_jumprelu_bsf_cfg,
    build_jumprelu_bsf_training_cfg,
    random_params,
)


@pytest.mark.parametrize("block_size", [0, 3])
def test_BSFConfig_rejects_d_sae_that_is_not_a_multiple_of_block_size(
    block_size: int,
):
    with pytest.raises(ValueError, match="multiple of block_size"):
        TopKBSFConfig(d_in=4, d_sae=8, block_size=block_size)
    with pytest.raises(ValueError, match="multiple of block_size"):
        JumpReLUTrainingBSFConfig(d_in=4, d_sae=8, block_size=block_size)


def test_BSFConfig_n_blocks_is_d_sae_divided_by_block_size():
    assert TopKBSFConfig(d_in=4, d_sae=12, block_size=3).n_blocks == 4


def test_BSF_block_helpers_use_contiguous_blocks():
    bsf = JumpReLUBSF(build_jumprelu_bsf_cfg(d_in=4, d_sae=6, block_size=2))
    acts = torch.tensor(
        [[3.0, -4.0, 0.0, 0.0, 0.0, -1.0], [1.0, 0.0, 2.0, 2.0, 0.5, 0.0]]
    )

    assert bsf.latent_block_ids.tolist() == [0, 0, 1, 1, 2, 2]
    assert_close(
        bsf.block_norms(acts),
        torch.tensor([[5.0, 0.0, 1.0], [1.0, 8.0**0.5, 0.5]]),
    )
    assert_close(
        bsf.sum_over_blocks(acts), torch.tensor([[-1.0, 0.0, -1.0], [1.0, 4.0, 0.5]])
    )
    assert_close(
        bsf.expand_blocks(torch.tensor([[1.0, 2.0, 3.0]])),
        torch.tensor([[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]]),
    )


def test_BSF_block_norms_gradient_is_zero_for_all_zero_blocks():
    bsf = JumpReLUBSF(build_jumprelu_bsf_cfg(d_in=4, d_sae=4, block_size=2))
    acts = torch.tensor([[3.0, -4.0, 0.0, 0.0]], requires_grad=True)

    bsf.block_norms(acts).sum().backward()

    assert acts.grad is not None
    assert_close(acts.grad, torch.tensor([[0.6, -0.8, 0.0, 0.0]]))


def test_BSF_get_W_dec_norm_gives_each_latent_the_frobenius_norm_of_its_block():
    bsf = JumpReLUBSF(build_jumprelu_bsf_cfg(d_in=2, d_sae=4, block_size=2))
    bsf.W_dec.data = torch.tensor([[3.0, 0.0], [0.0, 4.0], [1.0, 0.0], [0.0, 0.0]])

    assert_close(bsf.W_dec_block_norms(), torch.tensor([5.0, 1.0]))
    assert_close(bsf.get_W_dec_norm(), torch.tensor([5.0, 5.0, 1.0, 1.0]))


@torch.no_grad()
def test_BSF_fold_W_dec_norm_normalizes_blocks_not_latents_and_keeps_outputs():
    bsf = JumpReLUBSF(build_jumprelu_bsf_cfg(d_in=16, d_sae=64, block_size=4))
    random_params(bsf)
    # random_params makes every pre-activation positive and large, so center the
    # encoder and use thresholds near the block norms to get a mix of active blocks
    bsf.W_enc.data -= 0.5
    bsf.threshold.data = torch.rand(bsf.cfg.n_blocks) * 4
    x = torch.randn(100, 16)
    acts = bsf.encode(x)
    out = bsf(x)
    block_norms = bsf.W_dec_block_norms()
    active = acts != 0
    assert 0.1 < active.float().mean() < 0.9

    folded = deepcopy(bsf)
    folded.fold_W_dec_norm()

    assert_close(folded.W_dec_block_norms(), torch.ones(16))
    # rows inside a block keep their relative norms, so they are not all unit norm
    assert (folded.W_dec.norm(dim=-1) - 1).abs().max() > 0.1
    assert_close(folded.encode(x), acts * bsf.expand_blocks(block_norms), atol=1e-5)
    assert_close(folded(x), out, atol=1e-5)

    # folding each latent separately would change which blocks fire
    per_latent_folded = deepcopy(bsf)
    row_norms = bsf.W_dec.norm(dim=-1)
    per_latent_folded.W_dec.data /= row_norms.unsqueeze(1)
    per_latent_folded.W_enc.data *= row_norms
    per_latent_folded.b_enc.data *= row_norms
    assert not torch.equal(per_latent_folded.encode(x) != 0, active)


def test_TrainingBSF_get_dead_block_mask_needs_every_latent_of_a_block_dead():
    bsf = JumpReLUTrainingBSF(
        build_jumprelu_bsf_training_cfg(d_in=4, d_sae=6, block_size=2)
    )
    dead_neuron_mask = torch.tensor([True, True, True, False, False, False])

    assert bsf.get_dead_block_mask(dead_neuron_mask).tolist() == [True, False, False]
