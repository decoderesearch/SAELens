"""Tests for SAETransformerBridge.

These tests verify that SAETransformerBridge behaves identically to HookedSAETransformer
for the functionality it supports.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import pytest
import torch
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge

from sae_lens.analysis.compat import has_hooked_transformer

if TYPE_CHECKING or has_hooked_transformer():
    from sae_lens.analysis.hooked_sae_transformer import HookedSAETransformer
from sae_lens.analysis.sae_transformer_bridge import SAETransformerBridge
from sae_lens.analysis.sae_wrapper import _SAEWrapper, get_deep_attr, set_deep_attr
from sae_lens.saes.sae import SAE, SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from sae_lens.saes.transcoder import (
    SkipTranscoder,
    SkipTranscoderConfig,
    Transcoder,
    TranscoderConfig,
)
from sae_lens.util import get_special_token_ids
from tests.helpers import (
    TINYSTORIES_MODEL,
    assert_close,
    assert_not_close,
    boot_bridge_copy,
    random_params,
    requires_hooked_transformer,
)

MODEL = TINYSTORIES_MODEL
PROMPT = "Hello World!"


def make_sae(d_model: int, act_name: str) -> StandardSAE:
    sae_cfg = StandardSAEConfig(
        d_in=d_model,
        d_sae=d_model * 2,
        dtype="float32",
        device="cpu",
        metadata=SAEMetadata(
            model_name=MODEL,
            hook_name=act_name,
            hook_head_index=None,
            prepend_bos=True,
        ),
    )
    sae = StandardSAE(sae_cfg)
    sae.initialize_weights()  # Ensure weights are properly initialized
    return sae


@pytest.fixture(scope="module")
def hooked_model():
    if not has_hooked_transformer():
        pytest.skip("HookedTransformer was removed in transformer-lens 4.0")
    # Use from_pretrained_no_processing to match TransformerBridge behavior
    model = HookedSAETransformer.from_pretrained_no_processing(MODEL, device="cpu")
    yield model
    model.reset_saes()


@pytest.fixture(scope="module")
def bridge_model():
    model = boot_bridge_copy(MODEL)
    yield model
    model.reset_saes()


# =============================================================================
# Comparison tests: verify HookedSAETransformer and SAETransformerBridge match
# =============================================================================


def test_both_models_produce_same_logits_without_saes(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    hooked_logits = hooked_model(PROMPT)
    bridge_logits = bridge_model(PROMPT)
    assert_close(hooked_logits, bridge_logits, atol=1e-4)


def test_both_models_produce_same_logits_with_sae(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    hooked_model.add_sae(sae)
    hooked_logits = hooked_model(PROMPT)
    hooked_model.reset_saes()

    bridge_model.add_sae(sae)
    bridge_logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert_close(hooked_logits, bridge_logits, atol=1e-4)


def test_both_models_produce_same_logits_with_multiple_saes(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    d_model = hooked_model.cfg.d_model
    saes = [
        make_sae(d_model, "blocks.0.hook_mlp_out"),
        make_sae(d_model, "blocks.0.hook_resid_pre"),
    ]

    for sae in saes:
        hooked_model.add_sae(sae)
    hooked_logits = hooked_model(PROMPT)
    hooked_model.reset_saes()

    for sae in saes:
        bridge_model.add_sae(sae)
    bridge_logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert_close(hooked_logits, bridge_logits, atol=1e-4)


def test_use_error_term_preserves_original_output(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    hooked_original = hooked_model(PROMPT)
    bridge_original = bridge_model(PROMPT)

    hooked_model.add_sae(sae, use_error_term=True)
    hooked_with_sae = hooked_model(PROMPT)
    hooked_model.reset_saes()

    bridge_model.add_sae(sae, use_error_term=True)
    bridge_with_sae = bridge_model(PROMPT)
    bridge_model.reset_saes()

    # With use_error_term=True, output should match original
    assert_close(hooked_with_sae, hooked_original, atol=1e-4)
    assert_close(bridge_with_sae, bridge_original, atol=1e-4)
    assert_close(hooked_with_sae, bridge_with_sae, atol=1e-4)


def test_run_with_saes_matches(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    hooked_logits = hooked_model.run_with_saes(PROMPT, saes=[sae])
    bridge_logits = bridge_model.run_with_saes(PROMPT, saes=[sae])

    assert isinstance(hooked_logits, torch.Tensor)
    assert isinstance(bridge_logits, torch.Tensor)
    assert_close(hooked_logits, bridge_logits, atol=1e-4)
    assert len(hooked_model._acts_to_saes) == 0
    assert len(bridge_model._acts_to_saes) == 0


def test_saes_context_manager_matches(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    with hooked_model.saes(saes=[sae]):
        hooked_logits = hooked_model(PROMPT)

    with bridge_model.saes(saes=[sae]):
        bridge_logits = bridge_model(PROMPT)

    assert_close(hooked_logits, bridge_logits, atol=1e-4)
    assert len(hooked_model._acts_to_saes) == 0
    assert len(bridge_model._acts_to_saes) == 0


def test_run_with_cache_captures_sae_activations(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    hooked_model.add_sae(sae)
    hooked_logits, hooked_cache = hooked_model.run_with_cache(PROMPT)
    hooked_model.reset_saes()

    bridge_model.add_sae(sae)
    bridge_logits, bridge_cache = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    assert isinstance(hooked_logits, torch.Tensor)
    assert isinstance(bridge_logits, torch.Tensor)
    assert_close(hooked_logits, bridge_logits, atol=1e-4)

    # Check SAE activations are in cache (hook names differ due to alias resolution)
    assert "blocks.0.hook_mlp_out.hook_sae_acts_post" in hooked_cache
    assert "blocks.0.mlp.hook_out.hook_sae_acts_post" in bridge_cache

    hooked_sae_acts = hooked_cache["blocks.0.hook_mlp_out.hook_sae_acts_post"]
    bridge_sae_acts = bridge_cache["blocks.0.mlp.hook_out.hook_sae_acts_post"]
    assert_close(hooked_sae_acts, bridge_sae_acts, atol=1e-4)


# =============================================================================
# SAETransformerBridge-specific tests
# =============================================================================


def test_boot_transformers_loads_model(bridge_model: SAETransformerBridge) -> None:
    assert isinstance(bridge_model, SAETransformerBridge)
    assert hasattr(bridge_model, "_acts_to_saes")
    assert len(bridge_model._acts_to_saes) == 0


@pytest.mark.parametrize("center_writing_weights", [False, True])
def test_boot_transformers_applies_hooked_transformer_weight_processing_kwargs(
    center_writing_weights: bool,
) -> None:
    model = SAETransformerBridge.boot_transformers(
        MODEL,
        device="cpu",
        center_writing_weights=center_writing_weights,
        fold_ln=False,
    )
    assert isinstance(model, SAETransformerBridge)
    _, cache = model.run_with_cache(PROMPT)
    # Centering the weights that write to the residual stream makes each residual
    # vector have zero mean across d_model. SAETransformerBridge caches under the
    # resolved hook names, so use blocks.1.hook_out rather than the
    # blocks.1.hook_resid_post alias
    resid_means = cache["blocks.1.hook_out"].mean(dim=-1)
    if center_writing_weights:
        assert_close(resid_means, torch.zeros_like(resid_means), atol=1e-6)
    else:
        assert_not_close(resid_means, torch.zeros_like(resid_means), atol=1e-3)


@pytest.mark.skipif(
    not hasattr(TransformerBridge, "boot_native"),
    reason="TransformerBridge.boot_native requires a newer transformer-lens",
)
def test_boot_native_returns_sae_transformer_bridge() -> None:
    cfg = TransformerBridgeConfig(
        d_model=16,
        d_head=4,
        n_heads=4,
        d_mlp=32,
        n_layers=1,
        n_ctx=8,
        d_vocab=10,
        act_fn="relu",
    )
    model = SAETransformerBridge.boot_native(cfg, device="cpu")
    assert isinstance(model, SAETransformerBridge)
    sae = make_sae(model.cfg.d_model, "blocks.0.hook_resid_pre")
    _, cache = model.run_with_cache_with_saes(torch.tensor([[1, 2, 3]]), saes=[sae])
    assert_close(
        cache[model.get_sae_hook_name(sae)],
        sae.encode(cache[model.get_sae_hook_name(sae, "hook_sae_input")]),
    )


@pytest.mark.skipif(
    not hasattr(TransformerBridge, "boot_tl_legacy"),
    reason="TransformerBridge.boot_tl_legacy requires transformer-lens 4",
)
def test_boot_tl_legacy_returns_sae_transformer_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stand in for the checkpoint download: boot_tl_legacy's own loading isn't under test
    cfg = TransformerBridgeConfig(
        d_model=16, d_head=4, n_heads=4, d_mlp=32, n_layers=1, n_ctx=8, d_vocab=10
    )
    monkeypatch.setattr(
        TransformerBridge,
        "boot_tl_legacy",
        classmethod(lambda _cls, *_a, **_kw: TransformerBridge.boot_native(cfg)),
    )
    model = SAETransformerBridge.boot_tl_legacy("some/legacy-checkpoint")
    assert isinstance(model, SAETransformerBridge)
    assert model._acts_to_saes == {}


def test_add_sae_changes_output(bridge_model: SAETransformerBridge) -> None:
    original_logits = bridge_model(PROMPT)

    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    bridge_model.add_sae(sae)
    logits_with_sae = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert_not_close(original_logits, logits_with_sae)


def test_add_sae_updates__acts_to_saes(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    act_name = sae.cfg.metadata.hook_name
    assert act_name is not None

    bridge_model.add_sae(sae)
    assert len(bridge_model._acts_to_saes) == 1
    assert bridge_model._acts_to_saes[act_name].sae == sae
    bridge_model.reset_saes()


def test_add_sae_overwrites_previous_sae(bridge_model: SAETransformerBridge) -> None:
    sae1 = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    sae2 = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    act_name = sae1.cfg.metadata.hook_name
    assert act_name is not None

    bridge_model.add_sae(sae1)
    assert bridge_model._acts_to_saes[act_name].sae == sae1

    bridge_model.add_sae(sae2)
    assert len(bridge_model._acts_to_saes) == 1
    assert bridge_model._acts_to_saes[act_name].sae == sae2
    bridge_model.reset_saes()


def test_reset_sae_removes_sae(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    act_name = sae.cfg.metadata.hook_name
    assert act_name is not None

    bridge_model.add_sae(sae)
    assert len(bridge_model._acts_to_saes) == 1

    bridge_model._reset_sae(act_name)
    assert len(bridge_model._acts_to_saes) == 0


def test_reset_saes_removes_all_saes(bridge_model: SAETransformerBridge) -> None:
    d_model = bridge_model.cfg.d_model
    saes = [
        make_sae(d_model, "blocks.0.hook_mlp_out"),
        make_sae(d_model, "blocks.0.hook_resid_pre"),
    ]

    for sae in saes:
        bridge_model.add_sae(sae)
    assert len(bridge_model._acts_to_saes) == 2

    bridge_model.reset_saes()
    assert len(bridge_model._acts_to_saes) == 0


def test_saes_context_manager_removes_saes_after(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    assert len(bridge_model._acts_to_saes) == 0
    with bridge_model.saes(saes=[sae]):
        assert len(bridge_model._acts_to_saes) == 1
        bridge_model(PROMPT)
    assert len(bridge_model._acts_to_saes) == 0


def test_saes_context_manager_restores_previous_state(
    bridge_model: SAETransformerBridge,
) -> None:
    d_model = bridge_model.cfg.d_model
    sae1 = make_sae(d_model, "blocks.0.hook_mlp_out")
    sae2 = make_sae(d_model, "blocks.0.hook_mlp_out")
    act_name = sae1.cfg.metadata.hook_name
    assert act_name is not None

    bridge_model.add_sae(sae1)
    assert bridge_model._acts_to_saes[act_name].sae == sae1

    with bridge_model.saes(saes=[sae2]):
        assert bridge_model._acts_to_saes[act_name].sae == sae2

    assert bridge_model._acts_to_saes[act_name].sae == sae1
    bridge_model.reset_saes()


def test_run_with_saes_removes_saes_after(bridge_model: SAETransformerBridge) -> None:
    original_logits = bridge_model(PROMPT)
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    logits = bridge_model.run_with_saes(PROMPT, saes=[sae])

    assert isinstance(logits, torch.Tensor)
    assert isinstance(original_logits, torch.Tensor)
    assert_not_close(logits, original_logits)
    assert len(bridge_model._acts_to_saes) == 0


@pytest.mark.parametrize("detach", ["reset_saes", "replaced_by_add_sae"])
def test_detached_sae_gets_its_own_hook_names_back(
    bridge_model: SAETransformerBridge, detach: str
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    bridge_model.add_sae(sae)
    if detach == "replaced_by_add_sae":
        bridge_model.add_sae(
            make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
        )
    bridge_model.reset_saes()

    assert {hook.name for hook in sae.hook_dict.values()} == set(sae.hook_dict)
    _, cache = sae.run_with_cache(torch.randn(1, 2, sae.cfg.d_in))
    assert "hook_sae_acts_post" in cache


def test_sae_run_with_cache_uses_the_saes_own_hook_names_while_attached(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    never_attached_sae = copy.deepcopy(sae)
    sae_in = torch.randn(1, 2, sae.cfg.d_in)
    _, expected_cache = never_attached_sae.run_with_cache(sae_in)

    bridge_model.add_sae(sae)
    try:
        _, sae_cache = sae.run_with_cache(sae_in)
        _, model_cache = bridge_model.run_with_cache(PROMPT)
    finally:
        bridge_model.reset_saes()

    assert set(sae_cache) == set(expected_cache)
    assert_close(sae_cache["hook_sae_acts_post"], expected_cache["hook_sae_acts_post"])
    # the model's cache still names the SAE's hooks by their path in the model
    hook_path = bridge_model._resolve_hook_name("blocks.0.hook_mlp_out")
    assert f"{hook_path}.hook_sae_acts_post" in model_cache


def test_add_sae_with_use_error_term_flag(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    act_name = sae.cfg.metadata.hook_name
    assert act_name is not None
    # Resolve the alias to get the actual hook path
    actual_hook = bridge_model._resolve_hook_name(act_name)

    bridge_model.add_sae(sae, use_error_term=True)
    wrapper = get_deep_attr(bridge_model, actual_hook)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is True

    bridge_model.add_sae(sae, use_error_term=False)
    wrapper = get_deep_attr(bridge_model, actual_hook)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False

    # None defaults to SAE's setting (currently False)
    bridge_model.add_sae(sae, use_error_term=None)
    wrapper = get_deep_attr(bridge_model, actual_hook)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False  # SAE's use_error_term is False

    bridge_model.reset_saes()


def test_add_sae_respects_sae_use_error_term_setting(
    bridge_model: SAETransformerBridge,
) -> None:
    hook_name = "blocks.0.hook_mlp_out"
    sae = make_sae(bridge_model.cfg.d_model, hook_name)
    actual_hook = bridge_model._resolve_hook_name(hook_name)

    # When SAE has use_error_term=True and we pass None, should use SAE's setting
    sae._use_error_term = True  # Set directly to avoid deprecation warning
    bridge_model.add_sae(sae, use_error_term=None)
    wrapper = get_deep_attr(bridge_model, actual_hook)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is True  # Respects SAE's setting

    bridge_model.reset_saes()

    # Explicit False should override SAE's True
    bridge_model.add_sae(sae, use_error_term=False)
    wrapper = get_deep_attr(bridge_model, actual_hook)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False

    bridge_model.reset_saes()
    sae._use_error_term = False  # Reset to original


def test_use_error_term_restored_after_exception(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    original_use_error_term = sae.use_error_term

    try:
        with bridge_model.saes(saes=[sae], use_error_term=True):
            raise RuntimeError("Test exception")
    except RuntimeError:
        pass

    assert sae.use_error_term == original_use_error_term
    assert len(bridge_model._acts_to_saes) == 0


def test_hook_dict_includes_sae_hooks_when_attached(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    bridge_model.add_sae(sae)

    hook_dict = bridge_model.hook_dict
    # The alias blocks.0.hook_mlp_out resolves to blocks.0.mlp.hook_out
    assert "blocks.0.mlp.hook_out.hook_sae_acts_post" in hook_dict
    assert "blocks.0.mlp.hook_out.hook_sae_input" in hook_dict
    assert "blocks.0.mlp.hook_out.hook_sae_output" in hook_dict

    bridge_model.reset_saes()


def test_add_sae_keeps_hook_registry_values_as_hook_points(
    bridge_model: SAETransformerBridge,
) -> None:
    # TransformerBridge calls HookPoint methods on every registry value, e.g. to
    # remove hooks at the end of run_with_cache in transformer-lens v4
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    bridge_model.add_sae(sae)

    assert all(
        isinstance(hook, HookPoint) for hook in bridge_model._hook_registry.values()
    )
    # the hook point replaced by the SAE is hidden until the SAE is removed
    assert "blocks.0.mlp.hook_out" not in bridge_model.hook_dict
    bridge_model.reset_saes()
    assert "blocks.0.mlp.hook_out" in bridge_model.hook_dict


def test_sae_activations_same_regardless_of_use_error_term(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    bridge_model.add_sae(sae, use_error_term=False)
    _, cache_without_error = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    bridge_model.add_sae(sae, use_error_term=True)
    _, cache_with_error = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    # SAE activations should be identical regardless of use_error_term
    acts_without = cache_without_error["blocks.0.mlp.hook_out.hook_sae_acts_post"]
    acts_with = cache_with_error["blocks.0.mlp.hook_out.hook_sae_acts_post"]
    assert_close(acts_without, acts_with)


def test_sae_activations_match_manual_calculation(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    # Get activations without SAE inserted
    _, cache_no_sae = bridge_model.run_with_cache(PROMPT)
    mlp_out = cache_no_sae["blocks.0.mlp.hook_out"]

    # Get SAE activations with SAE inserted
    bridge_model.add_sae(sae)
    _, cache_with_sae = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    # Manually compute SAE activations
    manual_sae_acts = sae.encode(mlp_out)

    # Compare with cached SAE activations
    cached_sae_acts = cache_with_sae["blocks.0.mlp.hook_out.hook_sae_acts_post"]
    assert_close(manual_sae_acts, cached_sae_acts)


def test_gradients_match_between_hooked_and_bridge(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_sae(hooked_model.cfg.d_model, "blocks.0.hook_mlp_out")

    # Run hooked model with gradients
    hooked_model.add_sae(sae)
    hooked_logits = hooked_model(PROMPT)
    hooked_loss = hooked_logits.sum()
    hooked_loss.backward()
    assert sae.W_enc.grad is not None
    hooked_grad = sae.W_enc.grad.clone()
    sae.zero_grad()
    hooked_model.reset_saes()

    # Run bridge model with gradients
    bridge_model.add_sae(sae)
    bridge_logits = bridge_model(PROMPT)
    bridge_loss = bridge_logits.sum()
    bridge_loss.backward()
    assert sae.W_enc.grad is not None
    bridge_grad = sae.W_enc.grad.clone()
    sae.zero_grad()
    bridge_model.reset_saes()

    # Use relative tolerance since gradient magnitudes can be large
    # Small numerical differences accumulate during backprop
    assert_close(hooked_grad, bridge_grad, rtol=1e-2)


def test_add_sae_warns_for_invalid_hook_name(
    bridge_model: SAETransformerBridge, caplog: pytest.LogCaptureFixture
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.999.hook_mlp_out")

    with caplog.at_level("WARNING"):
        bridge_model.add_sae(sae)

    assert "No hook found for blocks.999.hook_mlp_out" in caplog.text
    assert len(bridge_model._acts_to_saes) == 0


def test_reset_sae_warns_for_unattached_sae(
    bridge_model: SAETransformerBridge, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        bridge_model._reset_sae("blocks.0.hook_mlp_out")

    assert "No SAE is attached to blocks.0.hook_mlp_out" in caplog.text


def test_run_with_cache_with_saes(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    logits, cache = bridge_model.run_with_cache_with_saes(PROMPT, saes=[sae])

    assert logits is not None
    assert "blocks.0.mlp.hook_out.hook_sae_acts_post" in cache
    assert len(bridge_model._acts_to_saes) == 0


def test_run_with_hooks_with_saes() -> None:
    # Use a fresh copy to avoid state issues from module-scoped fixtures
    model = boot_bridge_copy(MODEL)
    sae = make_sae(model.cfg.d_model, "blocks.0.hook_mlp_out")
    hook_called: list[str] = []

    def hook_fn(act: torch.Tensor, hook: HookPoint) -> torch.Tensor:
        assert hook.name is not None
        hook_called.append(hook.name)
        return act

    # Hook on the base hook point (not SAE internal hooks, which aren't in the registry)
    logits = model.run_with_hooks_with_saes(
        PROMPT,
        saes=[sae],
        fwd_hooks=[("blocks.0.hook_in", hook_fn)],
    )

    assert logits is not None
    assert "blocks.0.hook_in" in hook_called
    assert len(model._acts_to_saes) == 0


def test_run_with_saes_accepts_single_sae(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    logits = bridge_model.run_with_saes(PROMPT, saes=sae)

    assert logits is not None
    assert len(bridge_model._acts_to_saes) == 0


def test_saes_context_manager_accepts_single_sae(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")

    with bridge_model.saes(saes=sae):
        assert len(bridge_model._acts_to_saes) == 1
        bridge_model(PROMPT)

    assert len(bridge_model._acts_to_saes) == 0


def test_reset_saes_accepts_string_act_name(bridge_model: SAETransformerBridge) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    act_name = sae.cfg.metadata.hook_name

    bridge_model.add_sae(sae)
    assert len(bridge_model._acts_to_saes) == 1

    bridge_model.reset_saes(act_names=act_name)
    assert len(bridge_model._acts_to_saes) == 0


# =============================================================================
# Transcoder tests
# =============================================================================


def make_transcoder(d_model: int) -> Transcoder:
    """Create a transcoder: blocks.0.mlp.hook_in -> blocks.0.hook_mlp_out."""
    cfg = TranscoderConfig(
        d_in=d_model,
        d_sae=d_model * 2,
        d_out=d_model,
        apply_b_dec_to_input=False,
        metadata=SAEMetadata(
            hook_name="blocks.0.mlp.hook_in",
            hook_name_out="blocks.0.hook_mlp_out",
        ),
    )
    return Transcoder(cfg)


@pytest.fixture(scope="module")
def transcoder(bridge_model: SAETransformerBridge) -> Transcoder:
    return make_transcoder(bridge_model.cfg.d_model)


@pytest.fixture(scope="module")
def bridge_original_logits(bridge_model: SAETransformerBridge) -> torch.Tensor:
    return bridge_model(PROMPT)


def test_add_transcoder_changes_output(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    bridge_model.add_sae(transcoder)
    assert len(bridge_model._acts_to_saes) == 1
    logits_with_transcoder = bridge_model(PROMPT)
    assert_not_close(bridge_original_logits, logits_with_transcoder)
    bridge_model.reset_saes()


def test_transcoder_with_error_term_preserves_output(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    bridge_model.add_sae(transcoder, use_error_term=True)
    assert len(bridge_model._acts_to_saes) == 1
    logits_with_transcoder = bridge_model(PROMPT)
    bridge_model.reset_saes()
    assert_close(bridge_original_logits, logits_with_transcoder, atol=1e-4)


def test_transcoder_reset_removes_transcoder(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
) -> None:
    act_name = transcoder.cfg.metadata.hook_name
    bridge_model.add_sae(transcoder)
    assert len(bridge_model._acts_to_saes) == 1
    assert act_name in bridge_model._acts_to_saes
    bridge_model.reset_saes()
    assert len(bridge_model._acts_to_saes) == 0
    assert isinstance(bridge_model._hook_registry[act_name], HookPoint)


def test_transcoder_context_manager(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    act_name = transcoder.cfg.metadata.hook_name

    assert len(bridge_model._acts_to_saes) == 0
    with bridge_model.saes(saes=[transcoder]):
        assert len(bridge_model._acts_to_saes) == 1
        assert act_name in bridge_model._acts_to_saes
        logits_with_transcoder = bridge_model(PROMPT)
        assert_not_close(bridge_original_logits, logits_with_transcoder)

    assert len(bridge_model._acts_to_saes) == 0
    assert isinstance(bridge_model._hook_registry[act_name], HookPoint)


def test_transcoder_context_manager_with_error_term(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    with bridge_model.saes(saes=[transcoder], use_error_term=True):
        logits_with_transcoder = bridge_model(PROMPT)
        assert_close(bridge_original_logits, logits_with_transcoder, atol=1e-4)

    assert len(bridge_model._acts_to_saes) == 0


def test_add_sae_replacing_transcoder_detaches_it_from_output_hook(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.mlp.hook_in")
    bridge_model.add_sae(transcoder)
    bridge_model.add_sae(sae, use_error_term=True)
    assert_close(bridge_model(PROMPT), bridge_original_logits, atol=1e-4)

    bridge_model.reset_saes()
    output_hook = bridge_model._resolve_hook_name("blocks.0.hook_mlp_out")
    assert isinstance(get_deep_attr(bridge_model, output_hook), HookPoint)
    assert_close(bridge_model(PROMPT), bridge_original_logits, atol=1e-4)


def test_add_transcoder_replacing_sae_detaches_it_from_input_hook(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    input_hook = bridge_model._resolve_hook_name("blocks.0.mlp.hook_in")
    output_hook = bridge_model._resolve_hook_name("blocks.0.hook_mlp_out")
    _, clean_cache = bridge_model.run_with_cache(PROMPT)
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.mlp.hook_in")
    bridge_model.add_sae(sae)
    bridge_model.add_sae(transcoder, use_error_term=True)
    _, cache = bridge_model.run_with_cache(PROMPT)
    assert_close(
        cache[output_hook + ".hook_sae_output"]
        - cache[output_hook + ".hook_sae_error"],
        transcoder(clean_cache[input_hook]),
        atol=1e-4,
    )

    bridge_model.reset_saes()
    assert isinstance(get_deep_attr(bridge_model, input_hook), HookPoint)
    assert_close(bridge_model(PROMPT), bridge_original_logits, atol=1e-4)


@pytest.mark.parametrize("removal", ["run_with_saes", "reset_saes", "saes_context"])
def test_removing_transcoder_keeps_user_permanent_hooks_on_its_input_hook(
    removal: str,
) -> None:
    model = boot_bridge_copy(MODEL)
    original_logits = model(PROMPT)
    steering = torch.randn(model.cfg.d_model)
    model.add_perma_hook(
        "blocks.0.mlp.hook_in",
        lambda x, hook: x + steering,  # noqa: ARG005
    )
    steered_logits = model(PROMPT)
    assert_not_close(steered_logits, original_logits)

    transcoder = make_transcoder(model.cfg.d_model)
    if removal == "run_with_saes":
        model.run_with_saes(PROMPT, saes=[transcoder])
    elif removal == "reset_saes":
        model.add_sae(transcoder)
        model.reset_saes()
    else:
        with model.saes(saes=[transcoder]):
            model(PROMPT)

    # Only the transcoder's own input capture hook is removed
    assert_close(model(PROMPT), steered_logits)
    model.reset_hooks(including_permanent=True)
    assert_close(model(PROMPT), original_logits)


@pytest.mark.parametrize("transcoder_first", [False, True])
def test_sae_and_transcoder_sharing_output_hook_replace_each_other(
    transcoder_first: bool,
) -> None:
    model = boot_bridge_copy(MODEL)
    original_logits = model(PROMPT)
    sae = make_sae(model.cfg.d_model, "blocks.0.hook_mlp_out")
    transcoder = make_transcoder(model.cfg.d_model)
    first, second = (transcoder, sae) if transcoder_first else (sae, transcoder)

    model.add_sae(second)
    logits_second_only = model(PROMPT)
    model.reset_saes()

    model.add_sae(first)
    model.add_sae(second)
    # The SAE added last replaces the one already at blocks.0.hook_mlp_out
    assert list(model._acts_to_saes) == [second.cfg.metadata.hook_name]
    assert_close(model(PROMPT), logits_second_only)

    model.reset_saes()
    assert len(model._acts_to_saes) == 0
    assert_close(model(PROMPT), original_logits)


def test_saes_context_restores_sae_replaced_at_transcoder_output_hook() -> None:
    model = boot_bridge_copy(MODEL)
    original_logits = model(PROMPT)
    sae = make_sae(model.cfg.d_model, "blocks.0.hook_mlp_out")
    model.add_sae(sae)
    sae_logits = model(PROMPT)

    with model.saes(saes=[make_transcoder(model.cfg.d_model)]):
        assert list(model._acts_to_saes) == ["blocks.0.mlp.hook_in"]

    assert list(model._acts_to_saes) == ["blocks.0.hook_mlp_out"]
    assert_close(model(PROMPT), sae_logits)
    model.reset_saes()
    assert_close(model(PROMPT), original_logits)


def _alias_and_resolved_names(
    bridge_model: SAETransformerBridge, alias_first: bool
) -> tuple[str, str]:
    alias = "blocks.0.hook_mlp_out"
    resolved = bridge_model._resolve_hook_name(alias)
    assert resolved != alias
    return (alias, resolved) if alias_first else (resolved, alias)


@pytest.mark.parametrize("alias_first", [True, False])
def test_add_sae_replaces_sae_attached_under_other_name_for_same_hook(
    bridge_model: SAETransformerBridge, alias_first: bool
) -> None:
    first_name, second_name = _alias_and_resolved_names(bridge_model, alias_first)
    first = make_sae(bridge_model.cfg.d_model, first_name)
    second = make_sae(bridge_model.cfg.d_model, second_name)
    bridge_model.add_sae(second)
    expected = bridge_model(PROMPT)
    bridge_model.reset_saes()

    bridge_model.add_sae(first)
    bridge_model.add_sae(second)
    attached = list(bridge_model._acts_to_saes)
    logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert attached == [second_name]
    assert_close(logits, expected)


@pytest.mark.parametrize("alias_first", [True, False])
def test_run_with_saes_restores_sae_attached_under_other_name_for_same_hook(
    bridge_model: SAETransformerBridge, alias_first: bool
) -> None:
    first_name, second_name = _alias_and_resolved_names(bridge_model, alias_first)
    first = make_sae(bridge_model.cfg.d_model, first_name)
    second = make_sae(bridge_model.cfg.d_model, second_name)
    bridge_model.add_sae(first)
    expected = bridge_model(PROMPT)

    bridge_model.run_with_saes(PROMPT, saes=[second])
    attached = list(bridge_model._acts_to_saes)
    logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert attached == [first_name]
    assert_close(logits, expected)


@pytest.mark.parametrize("alias_first", [True, False])
def test_run_with_saes_given_both_names_for_same_hook_restores_previous_sae(
    bridge_model: SAETransformerBridge, alias_first: bool
) -> None:
    first_name, second_name = _alias_and_resolved_names(bridge_model, alias_first)
    d_model = bridge_model.cfg.d_model
    bridge_model.add_sae(make_sae(d_model, first_name))
    expected = bridge_model(PROMPT)

    bridge_model.run_with_saes(
        PROMPT, saes=[make_sae(d_model, second_name), make_sae(d_model, first_name)]
    )
    attached = list(bridge_model._acts_to_saes)
    logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert attached == [first_name]
    assert_close(logits, expected)


def test_transcoder_run_with_cache(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    # For transcoders, the wrapper is placed at output_hook, so cache keys use that
    output_hook = transcoder.cfg.metadata.hook_name_out
    assert output_hook is not None

    logits_with_transcoder, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[transcoder]
    )
    assert logits_with_transcoder is not None
    assert isinstance(logits_with_transcoder, torch.Tensor)
    assert_not_close(bridge_original_logits, logits_with_transcoder)
    # TransformerBridge uses different hook naming convention
    assert "blocks.0.mlp.hook_out.hook_sae_acts_post" in cache
    assert len(bridge_model._acts_to_saes) == 0


def test_transcoder_activations_match_manual_calculation(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
) -> None:
    input_hook = transcoder.cfg.metadata.hook_name
    output_hook = transcoder.cfg.metadata.hook_name_out
    assert input_hook is not None
    assert output_hook is not None

    # Resolve aliases to actual hook names for cache lookup
    input_hook_actual = bridge_model._resolve_hook_name(input_hook)
    output_hook_actual = bridge_model._resolve_hook_name(output_hook)

    # Get activations without transcoder inserted
    _, cache_no_transcoder = bridge_model.run_with_cache(PROMPT)
    mlp_input = cache_no_transcoder[input_hook_actual]

    # Get transcoder activations with transcoder inserted
    bridge_model.add_sae(transcoder)
    _, cache_with_transcoder = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    # Manually compute transcoder encode/decode
    manual_transcoder_acts = transcoder.encode(mlp_input)
    manual_transcoder_output = transcoder.decode(manual_transcoder_acts)

    # Compare cached activations with manual calculation
    cached_transcoder_acts = cache_with_transcoder[
        output_hook_actual + ".hook_sae_acts_post"
    ]
    assert_close(manual_transcoder_acts, cached_transcoder_acts)

    # Compare cached output with manual calculation
    # This verifies the output hook location is correctly overridden
    cached_transcoder_output = cache_with_transcoder[
        output_hook_actual + ".hook_sae_recons"
    ]
    assert_close(manual_transcoder_output, cached_transcoder_output)


def test_skip_transcoder_output_includes_skip_connection(
    bridge_model: SAETransformerBridge,
) -> None:
    transcoder = SkipTranscoder(
        SkipTranscoderConfig(
            d_in=bridge_model.cfg.d_model,
            d_sae=bridge_model.cfg.d_model * 2,
            d_out=bridge_model.cfg.d_model,
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(
                hook_name="blocks.0.mlp.hook_in",
                hook_name_out="blocks.0.hook_mlp_out",
            ),
        )
    )
    random_params(transcoder)
    input_hook = bridge_model._resolve_hook_name("blocks.0.mlp.hook_in")
    output_hook = bridge_model._resolve_hook_name("blocks.0.hook_mlp_out")
    _, clean_cache = bridge_model.run_with_cache(PROMPT)
    expected_output = transcoder(clean_cache[input_hook])

    _, cache = bridge_model.run_with_cache_with_saes(PROMPT, saes=[transcoder])
    assert_close(cache[output_hook + ".hook_sae_output"], expected_output)

    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[transcoder], use_error_term=True
    )
    assert_close(
        cache[output_hook + ".hook_sae_error"],
        clean_cache[output_hook] - expected_output,
    )


def test_mixed_sae_and_transcoder(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_resid_pre")
    transcoder_act_name = transcoder.cfg.metadata.hook_name
    sae_act_name = sae.cfg.metadata.hook_name

    bridge_model.add_sae(sae)
    bridge_model.add_sae(transcoder)
    assert len(bridge_model._acts_to_saes) == 2
    assert sae_act_name in bridge_model._acts_to_saes
    assert transcoder_act_name in bridge_model._acts_to_saes

    logits = bridge_model(PROMPT)
    assert_not_close(bridge_original_logits, logits)
    bridge_model.reset_saes()
    assert len(bridge_model._acts_to_saes) == 0


def test_run_with_saes_with_transcoder(
    bridge_model: SAETransformerBridge,
    transcoder: Transcoder,
    bridge_original_logits: torch.Tensor,
) -> None:
    logits = bridge_model.run_with_saes(PROMPT, saes=[transcoder])
    assert logits is not None
    assert isinstance(logits, torch.Tensor)
    assert_not_close(bridge_original_logits, logits)
    assert len(bridge_model._acts_to_saes) == 0


def test_transcoder_gradients_flow(
    bridge_model: SAETransformerBridge, transcoder: Transcoder
) -> None:
    bridge_model.add_sae(transcoder, use_error_term=False)
    output = bridge_model(PROMPT)
    loss = output.sum()
    loss.backward()

    assert transcoder.W_enc.grad is not None
    assert transcoder.W_dec.grad is not None
    assert transcoder.W_enc.grad.abs().sum() > 0
    assert transcoder.W_dec.grad.abs().sum() > 0

    transcoder.zero_grad()
    bridge_model.reset_saes()


def test_transcoder_with_error_term_gradients_flow(
    bridge_model: SAETransformerBridge, transcoder: Transcoder
) -> None:
    bridge_model.add_sae(transcoder, use_error_term=True)
    output = bridge_model(PROMPT)
    loss = output.sum()
    loss.backward()

    assert transcoder.W_enc.grad is not None
    assert transcoder.W_dec.grad is not None
    assert transcoder.W_enc.grad.abs().sum() > 0
    assert transcoder.W_dec.grad.abs().sum() > 0

    transcoder.zero_grad()
    bridge_model.reset_saes()


def test_transcoder_behavior_matches_hooked_transformer(
    hooked_model: HookedSAETransformer,
    bridge_model: SAETransformerBridge,
) -> None:
    transcoder = make_transcoder(hooked_model.cfg.d_model)

    hooked_model.add_sae(transcoder)
    hooked_logits = hooked_model(PROMPT)
    hooked_model.reset_saes()

    bridge_model.add_sae(transcoder)
    bridge_logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert_close(hooked_logits, bridge_logits, atol=1e-4)


def test_transcoder_with_error_term_matches_hooked_transformer(
    hooked_model: HookedSAETransformer,
    bridge_model: SAETransformerBridge,
) -> None:
    transcoder = make_transcoder(hooked_model.cfg.d_model)

    hooked_model.add_sae(transcoder, use_error_term=True)
    hooked_logits = hooked_model(PROMPT)
    hooked_model.reset_saes()

    bridge_model.add_sae(transcoder, use_error_term=True)
    bridge_logits = bridge_model(PROMPT)
    bridge_model.reset_saes()

    assert_close(hooked_logits, bridge_logits, atol=1e-4)


def test_error_term_unchanged_when_latents_ablated(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    act_name = "blocks.0.hook_mlp_out"
    sae = make_sae(hooked_model.cfg.d_model, act_name)

    # Run HookedSAETransformer without intervention to get baseline
    _, hooked_cache_baseline = hooked_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], use_error_term=True
    )
    hooked_error_baseline = hooked_cache_baseline[act_name + ".hook_sae_error"]
    hooked_acts_baseline = hooked_cache_baseline[act_name + ".hook_sae_acts_post"]

    # Run SAETransformerBridge without intervention to get baseline
    # Bridge uses different hook naming (blocks.0.mlp.hook_out vs blocks.0.hook_mlp_out)
    bridge_act_name = "blocks.0.mlp.hook_out"
    _, bridge_cache_baseline = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], use_error_term=True
    )
    bridge_error_baseline = bridge_cache_baseline[bridge_act_name + ".hook_sae_error"]
    bridge_acts_baseline = bridge_cache_baseline[
        bridge_act_name + ".hook_sae_acts_post"
    ]

    # Verify baselines have non-zero activations
    assert hooked_acts_baseline.abs().sum() > 0
    assert bridge_acts_baseline.abs().sum() > 0

    # Define hook to ablate all latents to zero
    def ablate_latents(tensor: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        return tensor * 0

    # Run with ablation intervention for HookedSAETransformer
    hooked_model.add_sae(sae, use_error_term=True)
    with hooked_model.hooks(
        fwd_hooks=[(act_name + ".hook_sae_acts_post", ablate_latents)]
    ):
        _, hooked_cache_ablated = hooked_model.run_with_cache(PROMPT)
    hooked_model.reset_saes()

    hooked_error_ablated = hooked_cache_ablated[act_name + ".hook_sae_error"]
    hooked_acts_ablated = hooked_cache_ablated[act_name + ".hook_sae_acts_post"]

    # Run with ablation intervention for SAETransformerBridge
    bridge_model.add_sae(sae, use_error_term=True)
    with bridge_model.hooks(
        fwd_hooks=[(bridge_act_name + ".hook_sae_acts_post", ablate_latents)]
    ):
        _, bridge_cache_ablated = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    bridge_error_ablated = bridge_cache_ablated[bridge_act_name + ".hook_sae_error"]
    bridge_acts_ablated = bridge_cache_ablated[bridge_act_name + ".hook_sae_acts_post"]

    # Verify latents are all zero after ablation
    assert hooked_acts_ablated.abs().sum() == 0
    assert bridge_acts_ablated.abs().sum() == 0

    # Verify error term is unchanged despite ablation
    assert_close(hooked_error_ablated, hooked_error_baseline, atol=1e-5)
    assert_close(bridge_error_ablated, bridge_error_baseline, atol=1e-5)

    # Verify both implementations match
    assert_close(hooked_error_ablated, bridge_error_ablated, atol=1e-5)


# =============================================================================
# get_sae_hook_name() tests
# =============================================================================


def test_get_sae_hook_name_resolves_alias_to_canonical(
    bridge_model: SAETransformerBridge,
) -> None:
    """get_sae_hook_name() resolves an SAE alias to the canonical Bridge path."""
    # blocks.0.hook_mlp_out is an alias; TransformerBridge resolves it to
    # blocks.0.mlp.hook_out.  A caller building a cache-lookup key from
    # sae.cfg.metadata.hook_name would get the wrong (alias-based) key.
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    result = bridge_model.get_sae_hook_name(sae)
    assert result == "blocks.0.mlp.hook_out.hook_sae_acts_post"


def test_get_sae_hook_name_with_non_alias_hook(
    bridge_model: SAETransformerBridge,
) -> None:
    """A canonical (non-aliased) hook name is returned unchanged."""
    # blocks.0.mlp.hook_out is already canonical — resolves to itself.
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.mlp.hook_out")
    result = bridge_model.get_sae_hook_name(sae)
    assert result == "blocks.0.mlp.hook_out.hook_sae_acts_post"


def test_get_sae_hook_name_with_custom_internal_hook(
    bridge_model: SAETransformerBridge,
) -> None:
    """get_sae_hook_name() respects a non-default internal hook suffix."""
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    assert bridge_model.get_sae_hook_name(sae, internal="hook_sae_input") == (
        "blocks.0.mlp.hook_out.hook_sae_input"
    )
    assert bridge_model.get_sae_hook_name(sae, internal="hook_sae_output") == (
        "blocks.0.mlp.hook_out.hook_sae_output"
    )


def test_get_sae_hook_name_matches_actual_cache_key(
    bridge_model: SAETransformerBridge,
) -> None:
    """get_sae_hook_name() must return a key that actually exists in the activation cache.

    get_sae_hook_name() must return the canonical path that Bridge actually registers.
    """
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    resolved_name = bridge_model.get_sae_hook_name(sae)

    bridge_model.add_sae(sae)
    _, cache = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    # The resolved key must be present in the cache.
    assert resolved_name in cache, f"Expected '{resolved_name}' in cache keys"
    # Like the bridge's own hook aliases, the alias-based key holds the same tensor.
    alias_based = f"{sae.cfg.metadata.hook_name}.hook_sae_acts_post"
    assert alias_based in cache
    assert_close(cache[alias_based], cache[resolved_name])


def test_get_sae_hook_name_uses_transcoder_output_hook(
    bridge_model: SAETransformerBridge,
) -> None:
    """Transcoders register internal hooks at the output hook, not the input hook."""
    transcoder = make_transcoder(bridge_model.cfg.d_model)

    resolved_name = bridge_model.get_sae_hook_name(transcoder)

    bridge_model.add_sae(transcoder)
    _, cache = bridge_model.run_with_cache(PROMPT)
    bridge_model.reset_saes()

    assert resolved_name == "blocks.0.mlp.hook_out.hook_sae_acts_post"
    assert resolved_name in cache
    assert "blocks.0.mlp.hook_in.hook_sae_acts_post" not in cache


# =============================================================================
# hook_z reshaping compatibility tests
# =============================================================================


def test_add_sae_disables_hook_z_reshaping_for_bridge_context(
    bridge_model: SAETransformerBridge,
) -> None:
    """Bridge's add_sae() must turn off hook_z reshaping for any attached SAE.

    TransformerBridge hooks deliver already-flattened ``(batch, pos, d_model)``
    tensors.  If hook_z reshaping were left enabled the SAE's reshape_fn_in
    would attempt ``einops.rearrange(..., 'n_heads d_head')`` on the wrong
    tensor shape, causing a runtime error.

    Fails without the hook_z-disable block in add_sae(); passes once it is
    present.
    """
    sae = make_sae(bridge_model.cfg.d_model, "blocks.0.hook_mlp_out")
    # Directly enable reshaping to simulate attaching a hook_z SAE.
    # We bypass turn_on_forward_pass_hook_z_reshaping()'s name-validation because
    # the Bridge hook used here is not a true _z endpoint; we are testing only
    # that add_sae() unconditionally disables the mode when it finds it set.
    sae.hook_z_reshaping_mode = True
    assert sae.hook_z_reshaping_mode is True  # pre-condition

    bridge_model.add_sae(sae)

    assert sae.hook_z_reshaping_mode is False  # Bridge must have disabled it
    bridge_model.reset_saes()


def test_reset_sae_restores_hook_z_reshaping_on_sae(
    bridge_model: SAETransformerBridge,
) -> None:
    """Bridge's _reset_sae() restores hook_z reshaping when the SAE config requests it.

    A hook_z SAE that was disabled by add_sae() should be usable again with a
    HookedSAETransformer after being detached from the Bridge.

    Fails without the hook_z-restore block in _reset_sae(); passes once it is
    present.
    """
    # Create a proper hook_z SAE.  The hook_name must end with "_z" so that
    # turn_on_forward_pass_hook_z_reshaping() passes its name validation.
    hook_z_cfg = StandardSAEConfig(
        d_in=bridge_model.cfg.d_model,
        d_sae=bridge_model.cfg.d_model * 2,
        dtype="float32",
        device="cpu",
        reshape_activations="hook_z",
        metadata=SAEMetadata(
            model_name=MODEL,
            hook_name="blocks.0.attn.hook_z",
            hook_head_index=None,
            prepend_bos=True,
        ),
    )
    sae = StandardSAE(hook_z_cfg)
    sae.initialize_weights()
    assert sae.hook_z_reshaping_mode is True  # enabled by __init__ for hook_z config

    # Simulate the disable that Bridge.add_sae() performs.
    sae.turn_off_forward_pass_hook_z_reshaping()
    assert sae.hook_z_reshaping_mode is False  # pre-condition for the restore test

    # Inject the SAE into bridge state using a valid bridge hook alias so that
    # _reset_sae()'s set_deep_attr and _hook_registry updates operate on a real path.
    hook_alias = "blocks.0.hook_mlp_out"
    actual_hook = bridge_model._resolve_hook_name(hook_alias)
    wrapper = _SAEWrapper(sae, use_error_term=False)
    wrapper.bridge_disabled_hook_z_reshaping = True  # type: ignore[reportArgumentType]
    set_deep_attr(bridge_model, actual_hook, wrapper)

    bridge_model._hook_registry[actual_hook] = wrapper  # type: ignore[assignment]
    bridge_model._acts_to_saes[hook_alias] = wrapper

    bridge_model._reset_sae(hook_alias)

    assert sae.hook_z_reshaping_mode is True  # must be restored by _reset_sae()


def test_reset_sae_preserves_user_disabled_hook_z_reshaping(
    bridge_model: SAETransformerBridge,
) -> None:
    """Bridge reset should not re-enable hook_z reshaping if Bridge did not disable it."""
    hook_z_cfg = StandardSAEConfig(
        d_in=bridge_model.cfg.d_model,
        d_sae=bridge_model.cfg.d_model * 2,
        dtype="float32",
        device="cpu",
        reshape_activations="hook_z",
        metadata=SAEMetadata(
            model_name=MODEL,
            hook_name="blocks.0.attn.hook_z",
            hook_head_index=None,
            prepend_bos=True,
        ),
    )
    sae = StandardSAE(hook_z_cfg)
    sae.initialize_weights()
    sae.turn_off_forward_pass_hook_z_reshaping()

    hook_alias = "blocks.0.hook_mlp_out"
    actual_hook = bridge_model._resolve_hook_name(hook_alias)
    wrapper = _SAEWrapper(sae, use_error_term=False)
    wrapper.bridge_disabled_hook_z_reshaping = False  # type: ignore[reportArgumentType]
    set_deep_attr(bridge_model, actual_hook, wrapper)

    bridge_model._hook_registry[actual_hook] = wrapper  # type: ignore[assignment]
    bridge_model._acts_to_saes[hook_alias] = wrapper

    bridge_model._reset_sae(hook_alias)

    assert sae.hook_z_reshaping_mode is False


@requires_hooked_transformer
def test_kk_hook_z_metadata_kwargs_reproduce_the_sae_training_activations() -> None:
    sae = SAE.from_pretrained("gpt2-small-hook-z-kk", "blocks.2.hook_z", device="cpu")
    # The kk SAEs were trained on HookedTransformer.from_pretrained activations, whose
    # default weight processing changes hook_z
    hooked_model = HookedSAETransformer.from_pretrained("gpt2", device="cpu")
    bridge = SAETransformerBridge.boot_transformers(
        "gpt2", device="cpu", **(sae.cfg.metadata.model_from_pretrained_kwargs or {})
    )
    hook_name = sae.cfg.metadata.hook_name
    _, hooked_cache = hooked_model.run_with_cache(PROMPT, names_filter=[hook_name])
    _, bridge_cache = bridge.run_with_cache_with_saes(PROMPT, saes=[sae])
    assert_close(
        bridge_cache[bridge.get_sae_hook_name(sae, "hook_sae_input")],
        hooked_cache[hook_name].flatten(-2, -1),
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "removal", ["run_with_saes", "reset_saes", "saes_context", "restore_replaced_sae"]
)
@pytest.mark.parametrize("sae_kind", ["sae", "transcoder"])
@pytest.mark.parametrize("compatibility_mode", [False, True])
def test_hooks_fire_after_sae_is_removed(
    compatibility_mode: bool, sae_kind: str, removal: str
) -> None:
    model = boot_bridge_copy(MODEL)
    if compatibility_mode:
        model.enable_compatibility_mode(disable_warnings=True)
    # Both replace blocks.0.mlp.hook_out, and the transcoder also hooks
    # blocks.0.mlp.hook_in. TransformerLens names like blocks.0.hook_mlp_out only
    # work in compatibility mode
    hook_names = ["blocks.0.mlp.hook_in", "blocks.0.mlp.hook_out"]
    if compatibility_mode:
        hook_names.append("blocks.0.hook_mlp_out")

    def new_sae() -> StandardSAE | Transcoder:
        if sae_kind == "transcoder":
            return make_transcoder(model.cfg.d_model)
        return make_sae(model.cfg.d_model, "blocks.0.hook_mlp_out")

    def names_seen_by_hooks() -> dict[str, list[str]]:
        seen: dict[str, list[str]] = {name: [] for name in hook_names}
        for name in hook_names:
            model.run_with_hooks(
                PROMPT,
                fwd_hooks=[(name, lambda _x, hook, n=name: seen[n].append(hook.name))],
            )
        return seen

    seen_before = names_seen_by_hooks()
    logits_before = model(PROMPT)
    assert all(seen_before.values())

    if removal == "run_with_saes":
        model.run_with_saes(PROMPT, saes=[new_sae()])
    elif removal == "reset_saes":
        model.add_sae(new_sae())
        model.reset_saes()
    elif removal == "saes_context":
        with model.saes(saes=[new_sae()]):
            model(PROMPT)
    else:
        # Exiting the context puts the first SAE back, then reset_saes removes it
        model.add_sae(new_sae())
        with model.saes(saes=[new_sae()]):
            model(PROMPT)
        model.reset_saes()

    assert names_seen_by_hooks() == seen_before
    assert_close(model(PROMPT), logits_before)


@pytest.mark.parametrize(
    "removal", ["run_with_saes", "reset_saes", "saes_context", "restore_replaced_sae"]
)
@pytest.mark.parametrize("compatibility_mode", [False, True])
def test_sae_on_list_valued_alias_changes_output_and_hooks_fire_after_removal(
    compatibility_mode: bool, removal: str
) -> None:
    model = boot_bridge_copy(MODEL)
    if compatibility_mode:
        model.enable_compatibility_mode(disable_warnings=True)
    # TransformerBridge aliases hook_embed to the first of
    # ["embed_ln.hook_out", "embed.hook_out"] that the model has
    sae = make_sae(model.cfg.d_model, "hook_embed")
    assert model.get_sae_hook_name(sae) == "embed.hook_out.hook_sae_acts_post"
    # On transformer-lens 3, aliases like hook_embed only work in compatibility mode
    hook_names = ["embed.hook_out"] + (["hook_embed"] if compatibility_mode else [])

    def names_seen_by_hooks() -> dict[str, list[str]]:
        seen: dict[str, list[str]] = {name: [] for name in hook_names}
        for name in hook_names:
            model.run_with_hooks(
                PROMPT,
                fwd_hooks=[(name, lambda _x, hook, n=name: seen[n].append(hook.name))],
            )
        return seen

    seen_before = names_seen_by_hooks()
    logits_before = model(PROMPT)
    assert all(seen_before.values())

    sae_logits = model.run_with_saes(PROMPT, saes=[sae])
    assert isinstance(sae_logits, torch.Tensor)
    assert_not_close(sae_logits, logits_before)

    if removal == "reset_saes":
        model.add_sae(sae)
        assert_close(model(PROMPT), sae_logits)
        model.reset_saes()
    elif removal == "saes_context":
        with model.saes(saes=[sae]):
            assert_close(model(PROMPT), sae_logits)
    elif removal == "restore_replaced_sae":
        # Exiting the context puts the first SAE back, then reset_saes removes it
        model.add_sae(sae)
        with model.saes(saes=[make_sae(model.cfg.d_model, "hook_embed")]):
            model(PROMPT)
        assert_close(model(PROMPT), sae_logits)
        model.reset_saes()

    assert names_seen_by_hooks() == seen_before
    assert_close(model(PROMPT), logits_before)


def test_resolve_hook_name_uses_first_existing_hook_in_list_valued_alias() -> None:
    model = boot_bridge_copy(MODEL)
    assert model._resolve_hook_name("hook_embed") == "embed.hook_out"
    model._hook_registry["embed_ln.hook_out"] = HookPoint()
    assert model._resolve_hook_name("hook_embed") == "embed_ln.hook_out"


# =============================================================================
# exclude_special_tokens tests
# =============================================================================

MLP_OUT_HOOK = "blocks.0.hook_mlp_out"


def make_random_sae(
    model: SAETransformerBridge, act_name: str = MLP_OUT_HOOK
) -> SAE[Any]:
    sae = make_sae(model.cfg.d_model, act_name)
    random_params(sae)
    return sae


def test_exclude_special_tokens_stored_on_wrapper(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)

    bridge_model.add_sae(sae)
    assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens is False
    bridge_model.reset_saes()

    bridge_model.add_sae(sae, exclude_special_tokens=True)
    assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens is True
    bridge_model.reset_saes()

    bridge_model.add_sae(sae, exclude_special_tokens=[1, 2, 3])
    assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens == [1, 2, 3]
    bridge_model.reset_saes()


def test_exclude_special_tokens_context_manager_stores_setting(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    with bridge_model.saes(saes=[sae], exclude_special_tokens=True):
        assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens is True
    assert len(bridge_model._acts_to_saes) == 0


def test_exclude_special_tokens_bypasses_special_positions_only(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    tokens = bridge_model.to_tokens(PROMPT, prepend_bos=True)
    is_special = torch.isin(
        tokens, torch.tensor(get_special_token_ids(bridge_model.tokenizer))
    )
    assert is_special[0, 0]
    assert not is_special.all()

    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )

    original = clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)]
    output = cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")]
    assert_close(output[is_special], original[is_special], atol=1e-5)
    assert_not_close(output[~is_special], original[~is_special], atol=1e-5)


def test_exclude_special_tokens_false_applies_sae_at_bos(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)

    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], prepend_bos=True
    )

    original = clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)]
    output = cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")]
    assert_not_close(output[:, 0], original[:, 0], atol=1e-5)


def test_exclude_special_tokens_list_bypasses_only_listed_ids(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    tokens = bridge_model.to_tokens(PROMPT, prepend_bos=True)
    target_id = int(tokens[0, 1].item())
    is_target = tokens == target_id
    assert is_target[0, 1]
    assert not is_target[0, 0]

    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=[target_id], prepend_bos=True
    )

    original = clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)]
    output = cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")]
    assert_close(output[is_target], original[is_target], atol=1e-5)
    assert_not_close(output[~is_target], original[~is_target], atol=1e-5)


def test_exclude_special_tokens_empty_list_matches_false(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    _, cache_empty = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=[], prepend_bos=True
    )
    _, cache_false = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=False, prepend_bos=True
    )
    hook = bridge_model.get_sae_hook_name(sae, "hook_sae_output")
    assert_close(cache_empty[hook], cache_false[hook], atol=1e-6)


def test_exclude_special_tokens_zeroes_sae_error_at_excluded_positions(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT,
        saes=[sae],
        use_error_term=True,
        exclude_special_tokens=True,
        prepend_bos=True,
    )
    error = cache[bridge_model.get_sae_hook_name(sae, "hook_sae_error")]
    assert torch.all(error[:, 0] == 0)
    assert error[:, 1:].abs().sum() > 0


def test_exclude_special_tokens_run_with_saes_honours_flag(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)

    bridge_model.add_sae(sae, exclude_special_tokens=True)
    expected = bridge_model(PROMPT, prepend_bos=True)
    bridge_model.reset_saes()

    logits = bridge_model.run_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )
    logits_without_flag = bridge_model.run_with_saes(
        PROMPT, saes=[sae], prepend_bos=True
    )

    assert isinstance(logits, torch.Tensor)
    assert isinstance(logits_without_flag, torch.Tensor)
    assert_close(logits, expected, atol=1e-5)
    assert_not_close(logits, logits_without_flag, atol=1e-5)
    assert len(bridge_model._acts_to_saes) == 0


def test_exclude_special_tokens_run_with_cache_with_saes_honours_flag(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    logits, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )
    assert logits is not None
    assert_close(
        cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")][:, 0],
        clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)][:, 0],
        atol=1e-5,
    )
    assert len(bridge_model._acts_to_saes) == 0


def test_exclude_special_tokens_run_with_hooks_with_saes_honours_flag(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    seen: list[torch.Tensor] = []

    def record(act: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        seen.append(act.clone())
        return act

    logits = bridge_model.run_with_hooks_with_saes(
        PROMPT,
        saes=[sae],
        fwd_hooks=[(bridge_model.get_sae_hook_name(sae, "hook_sae_output"), record)],
        exclude_special_tokens=True,
        prepend_bos=True,
    )

    assert logits is not None
    assert len(seen) == 1
    assert_close(
        seen[0][:, 0],
        clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)][:, 0],
        atol=1e-5,
    )
    assert len(bridge_model._acts_to_saes) == 0


def test_exclude_special_tokens_mask_cleared_after_forward(
    bridge_model: SAETransformerBridge,
) -> None:
    bridge_model.add_sae(make_random_sae(bridge_model), exclude_special_tokens=True)
    wrapper = bridge_model._acts_to_saes[MLP_OUT_HOOK]

    bridge_model(PROMPT)

    assert wrapper._token_mask is None
    bridge_model.reset_saes()


def test_exclude_special_tokens_mask_cleared_when_forward_raises(
    bridge_model: SAETransformerBridge,
) -> None:
    bridge_model.add_sae(make_random_sae(bridge_model), exclude_special_tokens=True)
    wrapper = bridge_model._acts_to_saes[MLP_OUT_HOOK]

    def raise_error(tensor: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        raise RuntimeError("boom")

    # blocks.0.hook_in fires before any SAE wrapper runs, so only the forward override
    # can clean the mask up
    with pytest.raises(RuntimeError, match="boom"):
        bridge_model.run_with_hooks(
            PROMPT, fwd_hooks=[("blocks.0.hook_in", raise_error)]
        )

    assert wrapper._token_mask is None
    bridge_model.reset_saes()


def test_exclude_special_tokens_token_tensor_input_matches_string_input(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    tokens = bridge_model.to_tokens(PROMPT, prepend_bos=True)
    hook = bridge_model.get_sae_hook_name(sae, "hook_sae_output")

    _, string_cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )
    _, tensor_cache = bridge_model.run_with_cache_with_saes(
        tokens, saes=[sae], exclude_special_tokens=True
    )

    assert_close(tensor_cache[hook], string_cache[hook], atol=1e-5)


def test_exclude_special_tokens_transcoder_bypasses_bos(
    bridge_model: SAETransformerBridge,
) -> None:
    transcoder = Transcoder(
        TranscoderConfig(
            d_in=bridge_model.cfg.d_model,
            d_sae=bridge_model.cfg.d_model * 2,
            d_out=bridge_model.cfg.d_model,
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(
                hook_name="blocks.0.mlp.hook_in",
                hook_name_out=MLP_OUT_HOOK,
            ),
        )
    )
    random_params(transcoder)
    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[transcoder], exclude_special_tokens=True, prepend_bos=True
    )

    original = clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)]
    output = cache[bridge_model.get_sae_hook_name(transcoder, "hook_sae_output")]
    assert_close(output[:, 0], original[:, 0], atol=1e-5)
    assert_not_close(output[:, 1:], original[:, 1:], atol=1e-5)


@requires_hooked_transformer
def test_exclude_special_tokens_matches_hooked_sae_transformer(
    hooked_model: HookedSAETransformer, bridge_model: SAETransformerBridge
) -> None:
    sae = make_random_sae(bridge_model)

    _, hooked_cache = hooked_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )
    _, bridge_cache = bridge_model.run_with_cache_with_saes(
        PROMPT, saes=[sae], exclude_special_tokens=True, prepend_bos=True
    )

    assert_close(
        bridge_cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")],
        hooked_cache[MLP_OUT_HOOK + ".hook_sae_output"],
        atol=1e-4,
    )


def test_exclude_special_tokens_kept_when_saes_context_restores_previous_sae(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model)
    replacement = make_random_sae(bridge_model)
    _, clean_cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)

    bridge_model.add_sae(sae, exclude_special_tokens=True)
    with bridge_model.saes(saes=[replacement], exclude_special_tokens=False):
        assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens is False
    assert bridge_model._acts_to_saes[MLP_OUT_HOOK].exclude_special_tokens is True

    _, cache = bridge_model.run_with_cache(PROMPT, prepend_bos=True)
    bridge_model.reset_saes()

    assert_close(
        cache[bridge_model.get_sae_hook_name(sae, "hook_sae_output")][:, 0],
        clean_cache[bridge_model._resolve_hook_name(MLP_OUT_HOOK)][:, 0],
        atol=1e-5,
    )


RESID_POST_HOOK = "blocks.0.hook_resid_post"
SAE_HOOK_SUFFIXES = [
    "hook_sae_input",
    "hook_sae_acts_post",
    "hook_sae_output",
]


def test_alias_sae_hook_names_work_in_names_filter(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model, RESID_POST_HOOK)
    alias_names = [f"{RESID_POST_HOOK}.{suffix}" for suffix in SAE_HOOK_SUFFIXES]

    bridge_model.add_sae(sae)
    _, alias_cache = bridge_model.run_with_cache(PROMPT, names_filter=alias_names)
    _, resolved_cache = bridge_model.run_with_cache(
        PROMPT,
        names_filter=[
            bridge_model.get_sae_hook_name(sae, suffix) for suffix in SAE_HOOK_SUFFIXES
        ],
    )
    bridge_model.reset_saes()

    assert set(alias_names) <= set(alias_cache.keys())
    for suffix in SAE_HOOK_SUFFIXES:
        assert_close(
            alias_cache[f"{RESID_POST_HOOK}.{suffix}"],
            resolved_cache[bridge_model.get_sae_hook_name(sae, suffix)],
            atol=1e-5,
        )
    assert_close(
        alias_cache[f"{RESID_POST_HOOK}.hook_sae_acts_post"],
        sae.encode(alias_cache[f"{RESID_POST_HOOK}.hook_sae_input"]),
        atol=1e-5,
    )


def test_alias_sae_hook_names_work_in_fwd_hooks(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model, RESID_POST_HOOK)
    seen: dict[str, torch.Tensor] = {}

    def set_acts_to_one(acts: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        seen["acts"] = acts.clone()
        return torch.ones_like(acts)

    bridge_model.add_sae(sae)
    unhooked_logits = bridge_model(PROMPT)
    alias_logits = bridge_model.run_with_hooks(
        PROMPT, fwd_hooks=[(f"{RESID_POST_HOOK}.hook_sae_acts_post", set_acts_to_one)]
    )
    resolved_logits = bridge_model.run_with_hooks(
        PROMPT,
        fwd_hooks=[(bridge_model.get_sae_hook_name(sae), set_acts_to_one)],
    )
    bridge_model.reset_saes()

    assert_not_close(alias_logits, unhooked_logits)
    assert_close(alias_logits, resolved_logits, atol=1e-5)
    assert seen["acts"].shape[-1] == sae.cfg.d_sae


def test_alias_sae_hook_names_work_for_error_term(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model, RESID_POST_HOOK)
    _, clean_cache = bridge_model.run_with_cache(PROMPT)
    clean_resid = clean_cache[bridge_model._resolve_hook_name(RESID_POST_HOOK)]

    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT,
        saes=[sae],
        use_error_term=True,
        names_filter=[
            f"{RESID_POST_HOOK}.hook_sae_error",
            f"{RESID_POST_HOOK}.hook_sae_output",
            f"{RESID_POST_HOOK}.hook_sae_recons",
        ],
    )

    assert_close(cache[f"{RESID_POST_HOOK}.hook_sae_output"], clean_resid, atol=1e-5)
    assert_close(
        cache[f"{RESID_POST_HOOK}.hook_sae_error"],
        clean_resid - cache[f"{RESID_POST_HOOK}.hook_sae_recons"],
        atol=1e-5,
    )


def test_alias_sae_hook_names_work_for_transcoder_output_hook(
    bridge_model: SAETransformerBridge,
) -> None:
    transcoder = make_transcoder(bridge_model.cfg.d_model)
    random_params(transcoder)
    output_alias = transcoder.cfg.metadata.hook_name_out
    input_alias = transcoder.cfg.metadata.hook_name
    assert output_alias is not None and input_alias is not None
    input_hook = bridge_model._resolve_hook_name(input_alias)
    _, clean_cache = bridge_model.run_with_cache(PROMPT)

    _, cache = bridge_model.run_with_cache_with_saes(
        PROMPT,
        saes=[transcoder],
        names_filter=[f"{output_alias}.hook_sae_output"],
    )

    assert_close(
        cache[f"{output_alias}.hook_sae_output"],
        transcoder(clean_cache[input_hook]),
    )


def test_alias_sae_hook_names_removed_by_reset_saes(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model, RESID_POST_HOOK)
    alias_name = f"{RESID_POST_HOOK}.hook_sae_acts_post"

    bridge_model.add_sae(sae)
    bridge_model.reset_saes()

    _, cache = bridge_model.run_with_cache(PROMPT)

    assert alias_name not in bridge_model.hook_dict
    assert alias_name not in cache
    assert bridge_model.get_sae_hook_name(sae) not in cache


def test_run_with_hooks_with_saes_use_error_term_restores_clean_output(
    bridge_model: SAETransformerBridge,
) -> None:
    sae = make_random_sae(bridge_model, RESID_POST_HOOK)
    clean_logits = bridge_model(PROMPT)

    with_error_term = bridge_model.run_with_hooks_with_saes(
        PROMPT, saes=[sae], use_error_term=True, fwd_hooks=[]
    )
    without_error_term = bridge_model.run_with_hooks_with_saes(
        PROMPT, saes=[sae], fwd_hooks=[]
    )

    assert_close(with_error_term, clean_logits, atol=1e-4)
    assert_not_close(without_error_term, clean_logits)
