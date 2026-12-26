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


def test_compute_exclusion_mask_unsqueezes_1d_token_tensor():
    tokens_1d = torch.tensor([0, 5, 1, 7])
    mask = compute_exclusion_mask(tokens_1d, [0, 7], tokenizer=None)
    assert mask.shape == (1, 4)
    assert mask.tolist() == [[True, False, False, True]]


def test_exclude_special_tokens_1d_token_tensor_preserves_batch_dim():
    from transformer_lens import HookedTransformerConfig

    from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
    from sae_lens.saes.sae import SAEMetadata
    from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig

    torch.manual_seed(0)
    cfg = HookedTransformerConfig(
        n_layers=1,
        d_model=16,
        d_head=8,
        n_heads=2,
        d_mlp=32,
        d_vocab=50,
        n_ctx=16,
        act_fn="relu",
        device="cpu",
    )
    model = HookedSAETransformer(cfg)
    sae_cfg = StandardSAEConfig(
        d_in=16,
        d_sae=32,
        metadata=SAEMetadata(hook_name="blocks.0.hook_resid_post"),
    )
    sae = StandardSAE(sae_cfg)

    tokens_1d = torch.tensor([1, 2, 3, 4, 5])
    tokens_2d = tokens_1d.unsqueeze(0)

    out_1d = model.run_with_saes(tokens_1d, saes=[sae], exclude_special_tokens=[1])
    out_2d = model.run_with_saes(tokens_2d, saes=[sae], exclude_special_tokens=[1])
    assert isinstance(out_1d, torch.Tensor)
    assert isinstance(out_2d, torch.Tensor)
    assert out_1d.shape == (1, 5, 50)
    assert torch.allclose(out_1d, out_2d, atol=1e-5)

    out_1d_err = model.run_with_saes(
        tokens_1d, saes=[sae], use_error_term=True, exclude_special_tokens=[1]
    )
    out_2d_err = model.run_with_saes(
        tokens_2d, saes=[sae], use_error_term=True, exclude_special_tokens=[1]
    )
    assert isinstance(out_1d_err, torch.Tensor)
    assert isinstance(out_2d_err, torch.Tensor)
    assert out_1d_err.shape == (1, 5, 50)
    assert torch.allclose(out_1d_err, out_2d_err, atol=1e-5)
