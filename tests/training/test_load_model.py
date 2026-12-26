import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.load_model import (
    HookedProxyLM,
    TransformerBridge,
    _extract_logits_from_output,
    load_model,
)
from tests.helpers import (
    assert_close,
    assert_not_close,
    requires_hooked_transformer,
)

if TYPE_CHECKING or has_hooked_transformer():
    from mamba_lens import HookedMamba
    from transformer_lens import HookedTransformer


@pytest.fixture
def gpt2_proxy_model():
    return load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
    )


@requires_hooked_transformer
def test_load_model_works_with_mamba():
    model = load_model(
        model_class_name="HookedMamba",
        model_name="state-spaces/mamba-130m",
        device="cpu",
    )
    assert isinstance(model, HookedMamba)


def test_load_model_with_transformer_bridge_matches_unprocessed_hf_model():
    model = load_model(
        model_class_name="TransformerBridge",
        model_name="tiny-stories-1M",
        device="cpu",
    )
    hf_model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    tokenizer = AutoTokenizer.from_pretrained("roneneldan/TinyStories-1M")
    input_ids = tokenizer.encode("Hello there, how are you?", return_tensors="pt")

    logits, cache = model.run_with_cache(input_ids)
    hf_output = hf_model(input_ids, output_hidden_states=True)

    assert_close(logits, hf_output.logits, atol=1e-4)
    # the final hidden state has the final layer norm applied, so skip it
    for i in range(len(hf_output.hidden_states) - 2):
        assert_close(
            cache[f"blocks.{i}.hook_resid_post"],
            hf_output.hidden_states[i + 1],
            atol=1e-5,
        )


@requires_hooked_transformer
def test_load_model_with_transformer_bridge_matches_hooked_transformer():
    hooked_model = load_model(
        model_class_name="HookedTransformer",
        model_name="tiny-stories-1M",
        device="cpu",
    )
    bridge_model = load_model(
        model_class_name="TransformerBridge",
        model_name="tiny-stories-1M",
        device="cpu",
    )
    assert isinstance(hooked_model, HookedTransformer)
    assert isinstance(bridge_model, TransformerBridge)
    prompts = [
        "Once upon a time there was a little dog.",
        "The cat sat on the mat and looked around.",
    ]
    tokens = hooked_model.to_tokens(prompts)
    assert torch.equal(bridge_model.to_tokens(prompts), tokens)

    hooked_logits, hooked_cache = hooked_model.run_with_cache(tokens)
    bridge_logits, bridge_cache = bridge_model.run_with_cache(tokens)

    assert isinstance(hooked_logits, torch.Tensor)
    assert_close(bridge_logits, hooked_logits, atol=1e-4)
    for hook_name in [
        "blocks.1.hook_resid_pre",
        "blocks.1.hook_resid_post",
        "blocks.0.hook_mlp_out",
        "blocks.0.mlp.hook_post",
        "blocks.0.attn.hook_z",
        "blocks.1.hook_attn_out",
    ]:
        assert_close(bridge_cache[hook_name], hooked_cache[hook_name], atol=1e-6)


@requires_hooked_transformer
def test_load_model_works_without_model_kwargs():
    model = load_model(
        model_class_name="HookedTransformer",
        model_name="tiny-stories-1M",
        device="cpu",
    )
    assert isinstance(model, HookedTransformer)


@requires_hooked_transformer
def test_load_model_works_with_model_kwargs():
    model = load_model(
        model_class_name="HookedTransformer",
        model_name="tiny-stories-1M",
        device="cpu",
        model_from_pretrained_kwargs={"dtype": "float16"},
    )
    assert isinstance(model, HookedTransformer)
    assert model.cfg.dtype == torch.float16


@requires_hooked_transformer
@pytest.mark.parametrize(
    "processing_kwargs",
    [
        {"center_writing_weights": True},
        {"fold_ln": True},
        {"center_unembed": True},
        {
            "fold_ln": True,
            "center_writing_weights": True,
            "center_unembed": True,
            "fold_value_biases": True,
        },
    ],
)
def test_load_model_with_transformer_bridge_applies_weight_processing_like_hooked_transformer(
    processing_kwargs: dict[str, bool],
):
    hooked_model = load_model(
        model_class_name="HookedTransformer",
        model_name="tiny-stories-1M",
        device="cpu",
        model_from_pretrained_kwargs=processing_kwargs,
    )
    bridge_model = load_model(
        model_class_name="TransformerBridge",
        model_name="tiny-stories-1M",
        device="cpu",
        model_from_pretrained_kwargs=processing_kwargs,
    )
    assert isinstance(hooked_model, HookedTransformer)
    tokens = hooked_model.to_tokens(
        [
            "Once upon a time there was a little dog.",
            "The cat sat on the mat and looked around.",
        ]
    )

    hooked_logits, hooked_cache = hooked_model.run_with_cache(tokens)
    bridge_logits, bridge_cache = bridge_model.run_with_cache(tokens)

    assert isinstance(hooked_logits, torch.Tensor)
    assert_close(bridge_logits, hooked_logits, atol=1e-4)
    for hook_name in [
        "blocks.1.hook_resid_post",
        "blocks.0.hook_mlp_out",
        "blocks.0.mlp.hook_post",
        "blocks.0.attn.hook_z",
    ]:
        assert_close(bridge_cache[hook_name], hooked_cache[hook_name], atol=1e-6)


@pytest.mark.parametrize("center_writing_weights", [False, True])
def test_load_model_with_transformer_bridge_centers_writing_weights_when_requested(
    center_writing_weights: bool,
):
    model = load_model(
        model_class_name="TransformerBridge",
        model_name="tiny-stories-1M",
        device="cpu",
        model_from_pretrained_kwargs={
            "center_writing_weights": center_writing_weights,
            "fold_ln": False,
        },
    )
    _, cache = model.run_with_cache("Once upon a time there was a little dog.")
    # Centering the weights that write to the residual stream makes each residual
    # vector have zero mean across d_model
    resid_means = cache["blocks.1.hook_resid_post"].mean(dim=-1)
    if center_writing_weights:
        assert_close(resid_means, torch.zeros_like(resid_means), atol=1e-6)
    else:
        assert_not_close(resid_means, torch.zeros_like(resid_means), atol=1e-3)


@pytest.mark.skipif(
    not hasattr(TransformerBridge, "boot_tl_legacy"),
    reason="TransformerBridge.boot_tl_legacy was added in transformer-lens 4.0",
)
def test_load_model_with_transformer_bridge_loads_legacy_transformer_lens_checkpoints():
    # gelu-1l (NeelNanda/GELU_1L512W_C4_Code) is in the old TransformerLens format,
    # which has no `model_type` in its config.json
    model = load_model(
        model_class_name="TransformerBridge",
        model_name="gelu-1l",
        device="cpu",
    )
    loss = model(
        "The quick brown fox jumps over the lazy dog. It was a sunny day in the park.",
        return_type="loss",
    )
    # Random weights would give about ln(d_vocab) = ln(48262) = 10.8
    assert loss.item() < 5.0
    assert "blocks.0.hook_mlp_out" in model.hook_dict


def test_load_model_with_transformer_bridge_accepts_device_map():
    model = load_model(
        model_class_name="TransformerBridge",
        model_name="tiny-stories-1M",
        device="cpu",
        model_from_pretrained_kwargs={"device_map": {"": "cpu"}},
    )
    hf_model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    tokenizer = AutoTokenizer.from_pretrained("roneneldan/TinyStories-1M")
    input_ids = tokenizer.encode("Hello there, how are you?", return_tensors="pt")

    assert_close(model(input_ids), hf_model(input_ids).logits, atol=1e-4)


@pytest.mark.parametrize(
    ("model_class_name", "expected_message"),
    [
        ("HookedTransformer", "model_class_name='TransformerBridge'"),
        ("HookedMamba", "mamba-lens is built on HookedTransformer"),
    ],
)
def test_load_model_raises_helpful_error_when_HookedTransformer_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, model_class_name: str, expected_message: str
):
    # transformer-lens >= 4.0 removed HookedTransformer
    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", None)
    with pytest.raises(ValueError, match=expected_message):
        load_model(
            model_class_name=model_class_name,
            model_name="tiny-stories-1M",
            device="cpu",
        )


def test_load_model_with_generic_huggingface_lm():
    model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
    )
    assert isinstance(model, HookedProxyLM)


def _spy_on_from_pretrained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch AutoModelForCausalLM.from_pretrained so the loaded model tracks
    whether `.to()` was subsequently called via a `_to_called` attribute."""
    real_from_pretrained = AutoModelForCausalLM.from_pretrained

    def fake_from_pretrained(*args, **kwargs):  # type: ignore
        # Strip device_map since we may not have accelerate installed in CI.
        m = real_from_pretrained(
            *args, **{k: v for k, v in kwargs.items() if k != "device_map"}
        )
        original_to = m.to

        def to_spy(*to_args, **to_kwargs):  # type: ignore
            m._to_called = True  # type: ignore
            return original_to(*to_args, **to_kwargs)

        m.to = to_spy  # type: ignore
        m._to_called = False  # type: ignore
        return m

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)


def test_load_model_skips_device_move_when_device_map_is_set(
    monkeypatch: pytest.MonkeyPatch,
):
    _spy_on_from_pretrained(monkeypatch)
    model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
        model_from_pretrained_kwargs={"device_map": "cpu"},
    )
    assert isinstance(model, HookedProxyLM)
    assert model.model._to_called is False  # type: ignore


def test_load_model_calls_device_move_when_device_map_is_explicitly_none(
    monkeypatch: pytest.MonkeyPatch,
):
    # device_map=None should be treated the same as no device_map kwarg.
    _spy_on_from_pretrained(monkeypatch)
    model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
        model_from_pretrained_kwargs={"device_map": None},
    )
    assert isinstance(model, HookedProxyLM)
    assert model.model._to_called is True  # type: ignore


def test_load_model_calls_device_move_when_device_map_is_not_set(
    monkeypatch: pytest.MonkeyPatch,
):
    _spy_on_from_pretrained(monkeypatch)
    model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
    )
    assert isinstance(model, HookedProxyLM)
    assert model.model._to_called is True  # type: ignore


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Test crashes Python interpreter on macOS"
)
def test_HookedProxyLM_gives_same_cached_states_as_original_implementation():
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    hooked_model = HookedProxyLM(hf_model, tokenizer)
    input_ids = tokenizer.encode("hi", return_tensors="pt")
    proxy_logits, cache = hooked_model.run_with_cache(input_ids)

    hf_output = hf_model(input_ids, output_hidden_states=True)

    assert_close(proxy_logits, hf_output.logits)
    for i in range(len(hf_output.hidden_states) - 2):
        assert_close(cache[f"transformer.h.{i}"], hf_output.hidden_states[i + 1])


@requires_hooked_transformer
def test_HookedProxyLM_gives_same_cached_states_as_tlens_implementation(
    gpt2_proxy_model: HookedProxyLM,
):
    tlens_model = HookedTransformer.from_pretrained_no_processing("gpt2", device="cpu")

    input_ids = tlens_model.to_tokens("hi")
    hf_cache = gpt2_proxy_model.run_with_cache(input_ids)[1]
    tlens_cache = tlens_model.run_with_cache(input_ids)[1]
    for i in range(12):
        assert_close(
            hf_cache[f"transformer.h.{i}"],
            tlens_cache[f"blocks.{i}.hook_resid_post"],
            atol=1e-3,
        )


@requires_hooked_transformer
def test_HookedProxyLM_forward_gives_same_output_as_tlens(
    gpt2_proxy_model: HookedProxyLM,
):
    tlens_model = HookedTransformer.from_pretrained("gpt2", device="cpu")

    batch_tokens = tlens_model.to_tokens("hi there")
    tlens_output = tlens_model(batch_tokens, return_type="both", loss_per_token=True)
    hf_output = gpt2_proxy_model(batch_tokens, return_type="both", loss_per_token=True)

    # Seems like tlens removes the means before softmaxing
    hf_logits_normed = hf_output[0] - hf_output[0].mean(dim=-1, keepdim=True)

    assert_close(tlens_output[0], hf_logits_normed, atol=1e-3)
    assert_close(tlens_output[1], hf_output[1], atol=1e-3)


def test_extract_logits_from_output_works_with_multiple_return_types():
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokens = tokenizer.encode("hi there", return_tensors="pt")
    out_dict = model(tokens, return_dict=True)
    out_tuple = model(tokens, return_dict=False)

    logits_dict = _extract_logits_from_output(out_dict)
    logits_tuple = _extract_logits_from_output(out_tuple)

    assert logits_dict is not None
    assert logits_tuple is not None
    assert_close(logits_dict, logits_tuple)


@requires_hooked_transformer
def test_HookedProxyLM_to_tokens_gives_same_output_as_tlens(
    gpt2_proxy_model: HookedProxyLM,
):
    tlens_model = HookedTransformer.from_pretrained("gpt2", device="cpu")

    tl_tokens = tlens_model.to_tokens(
        "hi there", prepend_bos=False, truncate=False, move_to_device=False
    )
    hf_tokens = gpt2_proxy_model.to_tokens(
        "hi there", prepend_bos=False, truncate=False, move_to_device=False
    )

    assert_close(tl_tokens, hf_tokens)


@pytest.mark.skipif(
    sys.platform == "darwin", reason="Test crashes Python interpreter on macOS"
)
def test_HookedProxyLM_gives_same_hidden_states_when_stop_at_layer_and_names_filter_are_set(
    gpt2_proxy_model: HookedProxyLM,
):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    input_ids = tokenizer.encode("hi", return_tensors="pt")
    layers = ["transformer.h.0", "transformer.h.1"]

    # Get initial hook counts for the modules we're interested in
    initial_hook_counts = {}
    for layer in layers:
        module = gpt2_proxy_model.named_modules_dict[layer]
        initial_hook_counts[layer] = len(module._forward_hooks)

    res_with_stop, cache_with_stop = gpt2_proxy_model.run_with_cache(
        input_ids,
        stop_at_layer=3,
        names_filter=layers,
    )

    # Verify hooks are removed after first run
    for layer in layers:
        module = gpt2_proxy_model.named_modules_dict[layer]
        assert (
            len(module._forward_hooks) == initial_hook_counts[layer]
        ), f"Stop hooks not removed from {layer}"

    res_no_stop, cache_no_stop = gpt2_proxy_model.run_with_cache(
        input_ids, names_filter=layers
    )

    # Verify hooks are still clean after second run
    for layer in layers:
        module = gpt2_proxy_model.named_modules_dict[layer]
        assert (
            len(module._forward_hooks) == initial_hook_counts[layer]
        ), f"Stop hooks not removed from {layer}"

    assert res_with_stop is None
    assert res_no_stop is not None
    for layer in layers:
        assert_close(cache_with_stop[layer], cache_no_stop[layer])


def test_HookedProxyLM_to_tokens_raises_error_on_invalid_prepend_bos(
    gpt2_proxy_model: HookedProxyLM,
):
    with pytest.raises(ValueError, match="Only works with prepend_bos=False"):
        gpt2_proxy_model.to_tokens("hi", prepend_bos=True)

    with pytest.raises(ValueError, match="Only works with prepend_bos=False"):
        gpt2_proxy_model.to_tokens("hi", prepend_bos=None)


def test_HookedProxyLM_to_tokens_raises_error_on_invalid_padding_side(
    gpt2_proxy_model: HookedProxyLM,
):
    with pytest.raises(ValueError, match="Only works with padding_side=None"):
        gpt2_proxy_model.to_tokens("hi", prepend_bos=False, padding_side="left")

    with pytest.raises(ValueError, match="Only works with padding_side=None"):
        gpt2_proxy_model.to_tokens("hi", prepend_bos=False, padding_side="right")


def test_HookedProxyLM_to_tokens_raises_error_on_invalid_truncate(
    gpt2_proxy_model: HookedProxyLM,
):
    with pytest.raises(ValueError, match="Only works with truncate=False"):
        gpt2_proxy_model.to_tokens("hi", prepend_bos=False, truncate=True)


def test_HookedProxyLM_to_tokens_raises_error_on_invalid_move_to_device(
    gpt2_proxy_model: HookedProxyLM,
):
    with pytest.raises(ValueError, match="Only works with move_to_device=False"):
        gpt2_proxy_model.to_tokens(
            "hi", prepend_bos=False, truncate=False, move_to_device=True
        )


def test_HookedProxyLM_forward_raises_error_on_invalid_return_type(
    gpt2_proxy_model: HookedProxyLM,
):
    tokens = gpt2_proxy_model.to_tokens(
        "hi", prepend_bos=False, move_to_device=False, truncate=False
    )

    with pytest.raises(NotImplementedError, match="Only return_type supported is"):
        gpt2_proxy_model.forward(tokens, return_type="loss")  # type: ignore

    with pytest.raises(NotImplementedError, match="Only return_type supported is"):
        gpt2_proxy_model.forward(tokens, return_type="activations")  # type: ignore


def test_HookedProxyLM_forward_raises_error_on_stop_at_layer_with_return_both(
    gpt2_proxy_model: HookedProxyLM,
):
    tokens = gpt2_proxy_model.to_tokens(
        "hi", prepend_bos=False, move_to_device=False, truncate=False
    )

    with pytest.raises(
        NotImplementedError,
        match="stop_at_layer is not supported for return_type='both'",
    ):
        gpt2_proxy_model.forward(
            tokens,
            return_type="both",
            stop_at_layer=3,
            _names_filter=["transformer.h.0"],
        )


def test_load_model_raises_on_unknown_model_class():
    with pytest.raises(ValueError, match="Unknown model class: FakeModelClass"):
        load_model(
            model_class_name="FakeModelClass",
            model_name="some-model",
            device="cpu",
        )


def test_extract_logits_from_output_raises_on_unknown_type():
    with pytest.raises(ValueError, match="Unsupported model output type"):
        _extract_logits_from_output("not a valid output type")


def test_extract_logits_from_output_works_with_object_logits_attribute():
    logits = torch.randn(2, 10)

    class FakeModelOutput:
        def __init__(self, logits: torch.Tensor | None):
            self.logits = logits

    result = _extract_logits_from_output(FakeModelOutput(logits))
    assert result is not None
    assert_close(result, logits)


def test_extract_logits_from_output_returns_none_when_object_logits_is_none():
    class FakeModelOutput:
        def __init__(self) -> None:
            self.logits = None

    result = _extract_logits_from_output(FakeModelOutput())
    assert result is None


def test_HookedProxyLM_hook_names_filters_registered_hooks():
    # Only the requested submodules should be in hook_dict and have a forward
    # hook registered. This keeps `torch.compile` from inserting a graph break
    # at every submodule of a large HF model.
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    requested = ["transformer.h.0", "transformer.h.5"]

    hooked = HookedProxyLM(hf_model, tokenizer, hook_names=requested)

    assert set(hooked.hook_dict) == set(requested)
    # The requested modules have one extra forward hook; non-requested ones don't.
    for name in requested:
        assert len(hf_model.get_submodule(name)._forward_hooks) == 1
    for unrequested in ["transformer.h.1", "transformer.h.11", "transformer.wte"]:
        assert len(hf_model.get_submodule(unrequested)._forward_hooks) == 0


def test_HookedProxyLM_hook_names_raises_on_unknown_name():
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    with pytest.raises(ValueError, match="hook_names not found as submodules"):
        HookedProxyLM(hf_model, tokenizer, hook_names=["transformer.h.0", "nope"])


def test_HookedProxyLM_no_hook_names_hooks_everything():
    # Default behavior (hook_names=None): every named submodule is hooked.
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    expected_count = sum(1 for name, _ in hf_model.named_modules() if name != "")

    hooked = HookedProxyLM(hf_model, tokenizer)

    assert len(hooked.hook_dict) == expected_count


def test_load_model_passes_hook_names_to_HookedProxyLM():
    requested = ["transformer.h.3"]
    model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
        hook_names=requested,
    )
    assert isinstance(model, HookedProxyLM)
    assert set(model.hook_dict) == set(requested)


@pytest.mark.parametrize("filter_kind", ["list", "string", "callable"])
def test_proxy_early_stop_accepts_cache_name_filters(filter_kind: str) -> None:
    model = torch.nn.Sequential()
    model.add_module("hidden", torch.nn.Identity())
    model.add_module("output", torch.nn.Identity())
    proxy = HookedProxyLM(model, tokenizer=MagicMock())
    tokens = torch.tensor([[1.0, 2.0]])
    visited = []
    model[1].register_forward_hook(lambda *_: visited.append(True))
    names_filter = {
        "list": ["hidden"],
        "string": "hidden",
        "callable": lambda name: name == "hidden",
    }[filter_kind]

    result, cache = proxy.run_with_cache(
        tokens, names_filter=names_filter, stop_at_layer=1
    )
    assert result is None
    assert set(cache) == {"hidden"}
    torch.testing.assert_close(cache["hidden"], tokens)
    assert not visited

    result, cache = proxy.run_with_cache(tokens, names_filter=names_filter)
    torch.testing.assert_close(result, tokens)
    torch.testing.assert_close(cache["hidden"], tokens)
    assert visited == [True]


@pytest.mark.parametrize(
    ("transformers_version", "expected_dtype_key"),
    [
        ("4.55.0", "torch_dtype"),
        ("4.56.0", "dtype"),
        ("5.0.0", "dtype"),
    ],
)
def test_load_model_hooked_transformer_with_tl_base_model_name_loads_custom_hf_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transformers_version: str,
    expected_dtype_key: str,
):
    fake_hf_model = MagicMock(name="hf_model")
    fake_tokenizer = MagicMock(name="tokenizer")
    fake_tl_model = MagicMock(name="tl_model")
    fake_tl_cls = MagicMock(name="HookedTransformer")
    fake_tl_cls.from_pretrained_no_processing.return_value = fake_tl_model

    hf_model_calls: list[tuple[str, dict[str, Any]]] = []
    tokenizer_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_model_from_pretrained(model_id: str, **kwargs: Any) -> MagicMock:
        hf_model_calls.append((model_id, kwargs))
        return fake_hf_model

    def fake_tok_from_pretrained(model_id: str, **kwargs: Any) -> MagicMock:
        tokenizer_calls.append((model_id, kwargs))
        return fake_tokenizer

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "sae_lens.load_model.AutoTokenizer.from_pretrained",
        fake_tok_from_pretrained,
    )
    monkeypatch.setattr(transformers, "__version__", transformers_version)

    caller_kwargs: dict[str, Any] = {
        "center_writing_weights": False,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "revision": "main",
        "token": "hf_test_token",
        "cache_dir": str(tmp_path / "cache"),
        "local_files_only": True,
        "subfolder": "weights",
        "device_map": "auto",
        "max_memory": {0: "10GiB"},
        "offload_folder": str(tmp_path / "offload"),
    }
    caller_kwargs_snapshot = dict(caller_kwargs)

    result = load_model(
        model_class_name="HookedTransformer",
        model_name="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        device="cpu",
        model_from_pretrained_kwargs=caller_kwargs,
        tl_base_model_name="meta-llama/Llama-3.1-8B",
    )

    assert result is fake_tl_model
    assert caller_kwargs == caller_kwargs_snapshot

    assert len(hf_model_calls) == 1
    hf_id, hf_kwargs = hf_model_calls[0]
    assert hf_id == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    assert hf_kwargs == {
        "trust_remote_code": True,
        "revision": "main",
        "token": "hf_test_token",
        "cache_dir": str(tmp_path / "cache"),
        "local_files_only": True,
        "subfolder": "weights",
        "device_map": "auto",
        "max_memory": {0: "10GiB"},
        "offload_folder": str(tmp_path / "offload"),
        expected_dtype_key: torch.bfloat16,
    }

    assert len(tokenizer_calls) == 1
    tok_id, tok_kwargs = tokenizer_calls[0]
    assert tok_id == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    assert tok_kwargs == {
        "trust_remote_code": True,
        "revision": "main",
        "token": "hf_test_token",
        "cache_dir": str(tmp_path / "cache"),
        "local_files_only": True,
        "subfolder": "weights",
    }

    fake_tl_cls.from_pretrained_no_processing.assert_called_once_with(
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        center_writing_weights=False,
        dtype="bfloat16",
        hf_model=fake_hf_model,
        tokenizer=fake_tokenizer,
    )


def test_load_model_hooked_transformer_pops_torch_dtype_for_hf_model(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_hf_model = MagicMock(name="hf_model")
    fake_tokenizer = MagicMock(name="tokenizer")
    fake_tl_cls = MagicMock(name="HookedTransformer")
    hf_model_calls: list[dict[str, Any]] = []

    def fake_model_from_pretrained(_model_id: str, **kwargs: Any) -> MagicMock:
        hf_model_calls.append(kwargs)
        return fake_hf_model

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "sae_lens.load_model.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: fake_tokenizer,
    )
    monkeypatch.setattr(transformers, "__version__", "4.56.0")

    load_model(
        model_class_name="HookedTransformer",
        model_name="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        device="cpu",
        model_from_pretrained_kwargs={"torch_dtype": torch.float16},
        tl_base_model_name="meta-llama/Llama-3.1-8B",
    )

    assert hf_model_calls == [{"dtype": torch.float16}]
    fake_tl_cls.from_pretrained_no_processing.assert_called_once_with(
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        hf_model=fake_hf_model,
        tokenizer=fake_tokenizer,
    )


def test_load_model_hooked_transformer_resolves_string_hf_model(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_hf_model = MagicMock(name="hf_model")
    fake_tokenizer = MagicMock(name="tokenizer")
    fake_tl_model = MagicMock(name="tl_model")
    fake_tl_cls = MagicMock(name="HookedTransformer")
    fake_tl_cls.from_pretrained_no_processing.return_value = fake_tl_model

    loaded_model_ids: list[str] = []
    loaded_tok_ids: list[str] = []

    def fake_model_from_pretrained(model_id: str, **_kwargs: Any) -> MagicMock:
        loaded_model_ids.append(model_id)
        return fake_hf_model

    def fake_tok_from_pretrained(model_id: str, **_kwargs: Any) -> MagicMock:
        loaded_tok_ids.append(model_id)
        return fake_tokenizer

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "sae_lens.load_model.AutoTokenizer.from_pretrained",
        fake_tok_from_pretrained,
    )

    result = load_model(
        model_class_name="HookedTransformer",
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        model_from_pretrained_kwargs={"hf_model": "custom/hf-model"},
    )

    assert result is fake_tl_model
    assert loaded_model_ids == ["custom/hf-model"]
    assert loaded_tok_ids == ["custom/hf-model"]
    fake_tl_cls.from_pretrained_no_processing.assert_called_once_with(
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        hf_model=fake_hf_model,
        tokenizer=fake_tokenizer,
    )


def test_load_model_hooked_transformer_preserves_preloaded_hf_model_and_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
):
    preloaded_model = MagicMock(name="preloaded_model")
    preloaded_tok = MagicMock(name="preloaded_tok")
    fake_tl_model = MagicMock(name="tl_model")
    fake_tl_cls = MagicMock(name="HookedTransformer")
    fake_tl_cls.from_pretrained_no_processing.return_value = fake_tl_model

    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Should not re-download preloaded model or tokenizer")

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained", fail_if_called
    )
    monkeypatch.setattr(
        "sae_lens.load_model.AutoTokenizer.from_pretrained", fail_if_called
    )

    result = load_model(
        model_class_name="HookedTransformer",
        model_name="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        device="cpu",
        model_from_pretrained_kwargs={
            "hf_model": preloaded_model,
            "tokenizer": preloaded_tok,
            "device_map": "auto",
        },
        tl_base_model_name="meta-llama/Llama-3.1-8B",
    )

    assert result is fake_tl_model
    fake_tl_cls.from_pretrained_no_processing.assert_called_once_with(
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        hf_model=preloaded_model,
        tokenizer=preloaded_tok,
    )


def test_load_model_transformer_bridge_ignores_tl_base_model_name(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_bridge = MagicMock(name="bridge")
    boot_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_boot(model_name: str, **kwargs: Any) -> MagicMock:
        boot_calls.append((model_name, kwargs))
        return fake_bridge

    monkeypatch.setattr("sae_lens.load_model.boot_transformer_bridge", fake_boot)

    result = load_model(
        model_class_name="TransformerBridge",
        model_name="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        device="cpu",
        tl_base_model_name="meta-llama/Llama-3.1-8B",
    )

    assert result is fake_bridge
    assert boot_calls == [
        ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", {"device": "cpu"})
    ]


def test_load_model_hooked_transformer_treats_empty_tl_base_model_name_as_none(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_tl_model = MagicMock(name="tl_model")
    fake_tl_cls = MagicMock(name="HookedTransformer")
    fake_tl_cls.from_pretrained_no_processing.return_value = fake_tl_model

    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(
            "Should not load custom HF model for empty tl_base_model_name"
        )

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained", fail_if_called
    )
    monkeypatch.setattr(
        "sae_lens.load_model.AutoTokenizer.from_pretrained", fail_if_called
    )

    result = load_model(
        model_class_name="HookedTransformer",
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
        tl_base_model_name="",
    )

    assert result is fake_tl_model
    fake_tl_cls.from_pretrained_no_processing.assert_called_once_with(
        model_name="meta-llama/Llama-3.1-8B",
        device="cpu",
    )


def test_load_model_hooked_transformer_rejects_empty_string_hf_model(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_tl_cls = MagicMock(name="HookedTransformer")

    def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Should not call from_pretrained for empty hf_model")

    monkeypatch.setattr("sae_lens.load_model.HookedTransformer", fake_tl_cls)
    monkeypatch.setattr(
        "sae_lens.load_model.AutoModelForCausalLM.from_pretrained", fail_if_called
    )

    with pytest.raises(ValueError, match="hf_model cannot be an empty string"):
        load_model(
            model_class_name="HookedTransformer",
            model_name="meta-llama/Llama-3.1-8B",
            device="cpu",
            model_from_pretrained_kwargs={"hf_model": ""},
        )
