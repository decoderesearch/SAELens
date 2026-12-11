import pytest
import torch

from sae_lens.analysis.sae_wrapper import compute_exclusion_mask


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
