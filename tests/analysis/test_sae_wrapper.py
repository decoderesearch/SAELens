import pytest
import torch

from sae_lens.analysis.sae_wrapper import (
    _SAEWrapper,
    compute_exclusion_mask,
    token_masks,
)
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from tests.helpers import assert_close, random_params


def test_compute_exclusion_mask_without_tokenizer_warns_and_excludes_nothing(
    caplog: pytest.LogCaptureFixture,
):
    tokens = torch.tensor([[0, 5, 1], [2, 0, 7]])

    with caplog.at_level("WARNING"):
        mask = compute_exclusion_mask(tokens, True, tokenizer=None)

    assert mask.tolist() == [[False, False, False], [False, False, False]]
    assert "no tokenizer is attached" in caplog.text


def test_compute_exclusion_mask_with_id_list_ignores_missing_tokenizer(
    caplog: pytest.LogCaptureFixture,
):
    tokens = torch.tensor([[0, 5, 1], [2, 0, 7]])

    with caplog.at_level("WARNING"):
        mask = compute_exclusion_mask(tokens, [0, 7], tokenizer=None)

    assert mask.tolist() == [[True, False, False], [False, True, True]]
    assert caplog.text == ""


def test_compute_exclusion_mask_unsqueezes_1d_token_tensor():
    tokens_1d = torch.tensor([0, 5, 1, 7])
    mask = compute_exclusion_mask(tokens_1d, [0, 7], tokenizer=None)
    assert mask.shape == (1, 4)
    assert mask.tolist() == [[True, False, False, True]]


@pytest.mark.parametrize("use_error_term", [False, True])
def test_SAEWrapper_excludes_the_same_positions_for_1d_and_2d_tokens(
    use_error_term: bool,
):
    sae = StandardSAE(StandardSAEConfig(d_in=16, d_sae=32))
    random_params(sae)
    wrapper = _SAEWrapper(
        sae, use_error_term=use_error_term, exclude_special_tokens=[1]
    )
    tokens = torch.tensor([1, 2, 3, 1, 5])
    # Models add a batch dimension to 1D tokens, so activations are always batched
    acts = torch.randn(1, 5, 16)

    def run(tokens: torch.Tensor) -> torch.Tensor:
        with token_masks([wrapper], tokens, {}, lambda x: x, tokenizer=None):
            return wrapper(acts)

    out = run(tokens)
    assert out.shape == acts.shape
    assert_close(out, run(tokens.unsqueeze(0)))
    assert_close(out[:, [0, 3]], acts[:, [0, 3]])
