from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from itertools import islice
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from datasets import Array2D, Dataset, Features, IterableDataset, Sequence, Value
from safetensors.torch import load_file
from transformers import AutoTokenizer

from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.config import LanguageModelSAERunnerConfig, PretokenizeRunnerConfig
from sae_lens.load_model import load_model
from sae_lens.pretokenize_runner import pretokenize_dataset
from sae_lens.saes.sae import SAE
from sae_lens.saes.standard_sae import StandardSAEConfig, StandardTrainingSAEConfig
from sae_lens.training.activations_store import (
    ActivationsStore,
    _filter_buffer_acts,
    _get_input_token_device,
    validate_pretokenized_dataset_tokenizer,
)
from sae_lens.transformer_lens_compat import HookedRootModule
from tests.helpers import (
    NEEL_NANDA_C4_10K_DATASET,
    TINYSTORIES_MODEL,
    assert_close,
    assert_not_close,
    boot_bridge_copy,
    build_runner_cfg,
    load_model_cached,
    load_model_copy,
    requires_hooked_transformer,
)

if TYPE_CHECKING or has_hooked_transformer():
    from transformer_lens import HookedTransformer


def hf_to_tokens(
    model: HookedTransformer, text: str, prepend_bos: bool = False
) -> list[int]:
    """
    Helper to tokenize text in a transformers v4/v5 invariant manner.

    TransformerLens loads tokenizers with add_bos_token=True via
    get_tokenizer_with_bos(). The behavior of this setting changed between
    transformers v4 and v5:

    - v4: tokenizer.encode("text") does NOT auto-prepend BOS, even when
      add_bos_token=True is set at initialization. The attribute is stored but
      not applied during encoding.
    - v5: tokenizer.encode("text") DOES auto-prepend BOS when add_bos_token=True,
      as the setting is now properly respected by the tokenizer backend.

    TransformerLens detects this at runtime via:
        tokenizer_prepends_bos = len(tokenizer.encode("")) > 0

    Its to_tokens() method then handles BOS correctly in either version:
    - If prepend_bos=True and tokenizer_prepends_bos=False (v4): manually prepends
    - If prepend_bos=False and tokenizer_prepends_bos=True (v5): removes auto-BOS

    This helper uses to_tokens() to ensure consistent tokenization across versions. Once v5 is the minimum supported
    version or we decide to require v5 for testing, we can remove this helper and refactor tests to use
    tokenizer.encode() again.

    Args:
        model: HookedTransformer model with tokenizer
        text: Text to tokenize
        prepend_bos: Whether to prepend BOS token

    Returns:
        List of token IDs
    """
    assert model.tokenizer is not None
    return (
        model.to_tokens(text, prepend_bos=prepend_bos, move_to_device=False)
        .squeeze(0)
        .tolist()
    )


# Define a new fixture for different configurations
@pytest.fixture(
    params=[
        {
            "model_name": "tiny-stories-1M",
            "dataset_path": NEEL_NANDA_C4_10K_DATASET,
            "hook_name": "blocks.1.hook_resid_pre",
            "d_in": 64,
            "normalize_activations": "expected_average_only_in",
            "streaming": False,
        },
        {
            "model_name": "tiny-stories-1M",
            "dataset_path": NEEL_NANDA_C4_10K_DATASET,
            "hook_name": "blocks.1.attn.hook_z",
            "d_in": 64,
            "streaming": False,
        },
        {
            "model_name": "gpt2",
            "dataset_path": "apollo-research/Skylion007-openwebtext-tokenizer-gpt2",
            "hook_name": "blocks.1.hook_resid_pre",
            "d_in": 768,
            "context_size": 1024,
            "streaming": True,
        },
        {
            "model_name": "gpt2",
            "dataset_path": NEEL_NANDA_C4_10K_DATASET,
            "hook_name": "blocks.1.hook_resid_pre",
            "d_in": 768,
            "exclude_special_tokens": True,
            "streaming": False,
        },
    ],
    ids=[
        "c4-10k-resid-pre",
        "c4-10k-attn-out",
        "gpt2-tokenized",
        "gpt2",
    ],
)
def cfg(
    request: pytest.FixtureRequest,
) -> LanguageModelSAERunnerConfig[StandardTrainingSAEConfig]:
    # This function will be called with each parameter set
    params = request.param
    return build_runner_cfg(**params)


@pytest.fixture
def model(cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig]):
    return load_model_cached(cfg.model_name)


# tests involving loading real models / real datasets are very slow
# so do lots of stuff in this one test to make each load of model / data count
# uv run pytest tests/training/test_activations_store.py -k 'test_activations_store__shapes_look_correct_with_real_models_and_datasets' --profile-svg -s
def test_activations_store__shapes_look_correct_with_real_models_and_datasets(
    cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
    model: HookedTransformer,
):
    # --- first, test initialisation ---

    # config if you want to benchmark this:
    #
    # cfg.context_size = 1024
    # cfg.n_sequences_in_buffer = 64
    # cfg.store_batch_size_prompts = 16

    store = ActivationsStore.from_config(model, cfg)

    assert store.model == model

    assert isinstance(store.iterable_sequences, Iterable)

    # --- Next, get batch tokens and assert they look correct ---

    batch = store.get_batch_tokens()

    assert isinstance(batch, torch.Tensor)
    assert batch.shape == (
        store.store_batch_size_prompts,
        store.context_size,
    )
    assert batch.device == store.device

    # --- Next, get activations and assert they look correct ---

    activations = store.get_activations(batch)

    assert isinstance(activations, torch.Tensor)
    assert activations.shape == (
        store.store_batch_size_prompts,
        store.context_size,
        store.d_in,
    )
    assert activations.device == store.device

    # --- Next, get LLM batch and assert it looks correct ---

    act_batch, tok_batch = store.get_raw_llm_batch()

    assert isinstance(act_batch, torch.Tensor)
    assert isinstance(tok_batch, torch.Tensor)
    batch_size_expected = store.store_batch_size_prompts * store.context_size

    assert act_batch.shape == (batch_size_expected, store.d_in)
    assert tok_batch.shape == (batch_size_expected,)
    assert act_batch.device == store.device
    assert tok_batch.device == store.device


def test_activations_store__get_activations_head_hook(ts_model: HookedTransformer):
    cfg = build_runner_cfg(
        hook_name="blocks.0.attn.hook_q",
        hook_head_index=2,
        d_in=4,
    )
    activation_store_head_hook = ActivationsStore.from_config(ts_model, cfg)
    batch = activation_store_head_hook.get_batch_tokens()
    activations = activation_store_head_hook.get_activations(batch)

    assert isinstance(activations, torch.Tensor)
    assert activations.shape == (
        activation_store_head_hook.store_batch_size_prompts,
        activation_store_head_hook.context_size,
        activation_store_head_hook.d_in,
    )
    assert activations.device == activation_store_head_hook.device


def test_activations_store__buffer_holds_n_sequences_in_buffer_sequences(
    ts_model: HookedTransformer,
):
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    buffer_size = 4 * 5  # n_sequences_in_buffer * context_size
    fits_buffer_cfg = build_runner_cfg(
        n_sequences_in_buffer=4,
        context_size=5,
        store_batch_size_prompts=8,
        train_batch_size_tokens=buffer_size,
    )
    exceeds_buffer_cfg = build_runner_cfg(
        n_sequences_in_buffer=4,
        context_size=5,
        store_batch_size_prompts=8,
        train_batch_size_tokens=buffer_size + 1,
    )

    fits_buffer_store = ActivationsStore.from_config(
        ts_model, fits_buffer_cfg, override_dataset=dataset
    )
    assert fits_buffer_store.next_batch().shape[0] == buffer_size

    exceeds_buffer_store = ActivationsStore.from_config(
        ts_model, exceeds_buffer_cfg, override_dataset=dataset
    )
    with pytest.raises(ValueError, match="Buffer size must be greater than or equal"):
        exceeds_buffer_store.next_batch()


def test_activations_store__default_buffer_holds_a_default_training_batch(
    ts_model: HookedTransformer,
):
    dataset = Dataset.from_list([{"text": "hello world " * 100}] * 100)
    cfg = LanguageModelSAERunnerConfig(
        sae=StandardTrainingSAEConfig(d_in=ts_model.cfg.d_model, d_sae=128),
        is_dataset_tokenized=False,
    )
    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    assert store.next_batch().shape == (
        cfg.train_batch_size_tokens,
        ts_model.cfg.d_model,
    )


def test_activations_store__get_activations__autocast_lm_runs_the_llm_in_bfloat16(
    ts_model: HookedTransformer,
):
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    store = ActivationsStore.from_config(
        ts_model, build_runner_cfg(), override_dataset=dataset
    )
    autocast_store = ActivationsStore.from_config(
        ts_model, build_runner_cfg(autocast_lm=True), override_dataset=dataset
    )
    batch = store.get_batch_tokens()

    activations = store.get_activations(batch)
    autocast_activations = autocast_store.get_activations(batch)

    # autocast must perturb the activations, but only within bfloat16 rounding
    # of the full-precision ones
    assert_not_close(autocast_activations, activations)
    assert_close(autocast_activations, activations, atol=3e-3)


@requires_hooked_transformer
def test_activations_store__get_activations__gives_same_results_with_hf_model_and_tlens_model():
    hf_model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
    )
    tlens_model = load_model_copy("HookedTransformer", "gpt2")
    dataset = Dataset.from_list(
        [
            {"text": "hello world"},
        ]
        * 100
    )

    cfg = build_runner_cfg(hook_name="blocks.4.hook_resid_post", d_in=768)
    store_tlens = ActivationsStore.from_config(
        tlens_model, cfg, override_dataset=dataset
    )
    batch_tlens = store_tlens.get_batch_tokens()
    activations_tlens = store_tlens.get_activations(batch_tlens)

    cfg = build_runner_cfg(hook_name="transformer.h.4", d_in=768)
    store_hf = ActivationsStore.from_config(hf_model, cfg, override_dataset=dataset)
    batch_hf = store_hf.get_batch_tokens()
    activations_hf = store_hf.get_activations(batch_hf)

    assert_close(activations_hf, activations_tlens, atol=1e-3)


@requires_hooked_transformer
def test_activations_store__get_activations__gives_same_results_with_transformer_bridge_and_hooked_transformer():
    hooked_model = load_model_copy("HookedTransformer", "tiny-stories-1M")
    bridge_model = load_model_copy("TransformerBridge", "tiny-stories-1M")
    dataset = Dataset.from_list(
        [
            {"text": "Once upon a time there was a little dog named Max."},
            {"text": "The cat sat on the mat and looked around the room."},
        ]
        * 50
    )
    cfg = build_runner_cfg(hook_name="blocks.1.hook_resid_post", d_in=64)
    store_hooked = ActivationsStore.from_config(
        hooked_model, cfg, override_dataset=dataset
    )
    store_bridge = ActivationsStore.from_config(
        bridge_model, cfg, override_dataset=dataset
    )

    batch_tokens = store_hooked.get_batch_tokens()
    assert torch.equal(store_bridge.get_batch_tokens(), batch_tokens)
    assert_close(
        store_bridge.get_activations(batch_tokens),
        store_hooked.get_activations(batch_tokens),
        atol=1e-6,
    )


# 12 is divisible by the length of "hello world", 11 and 13 are not
@pytest.mark.parametrize("context_size", [11, 12, 13])
def test_activations_store__get_batch_tokens__fills_the_context_separated_by_bos(
    ts_model: HookedTransformer, context_size: int
):
    assert ts_model.tokenizer is not None
    dataset = Dataset.from_list(
        [
            {"text": "hello world"},
        ]
        * 100
    )
    cfg = build_runner_cfg(
        store_batch_size_prompts=2,
        context_size=context_size,
    )

    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    encoded_text = hf_to_tokens(ts_model, "hello world", prepend_bos=True)
    tokens = activation_store.get_batch_tokens()
    assert tokens.shape == (2, context_size)  # batch_size x context_size
    all_expected_tokens = (encoded_text * ceil(2 * context_size / len(encoded_text)))[
        : 2 * context_size
    ]
    expected_tokens1 = all_expected_tokens[:context_size]
    expected_tokens2 = all_expected_tokens[context_size:]
    if expected_tokens2[0] != ts_model.tokenizer.bos_token_id:
        expected_tokens2 = [ts_model.tokenizer.bos_token_id] + expected_tokens2[:-1]
    assert tokens[0].tolist() == expected_tokens1
    assert tokens[1].tolist() == expected_tokens2


def test_activations_store__iterate_raw_dataset_tokens__tokenizes_each_example_in_order(
    ts_model: HookedTransformer,
):
    tokenizer = ts_model.tokenizer
    assert tokenizer is not None
    cfg = build_runner_cfg()
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
    )
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    iterator = activation_store._iterate_raw_dataset_tokens()

    expected1 = hf_to_tokens(ts_model, "hello world1", prepend_bos=False)
    expected2 = hf_to_tokens(ts_model, "hello world2", prepend_bos=False)
    expected3 = hf_to_tokens(ts_model, "hello world3", prepend_bos=False)
    assert next(iterator).tolist() == expected1
    assert next(iterator).tolist() == expected2
    assert next(iterator).tolist() == expected3


def test_activations_store__iterate_raw_dataset_tokens__can_handle_long_examples(
    ts_model: HookedTransformer,
):
    cfg = build_runner_cfg()
    dataset = Dataset.from_list(
        [
            {"text": " France" * 3000},
        ]
    )
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    iterator = activation_store._iterate_raw_dataset_tokens()

    assert len(next(iterator).tolist()) == 3000


def test_activations_store_goes_to_cpu(ts_model: HookedTransformer):
    cfg = build_runner_cfg(act_store_device="cpu")
    activation_store = ActivationsStore.from_config(ts_model, cfg)
    activations = activation_store.next_batch()
    assert activations[0].device == torch.device("cpu")
    assert activations[1] is not None
    assert activations[1].device == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU to test on.")
def test_activations_store_with_model_on_gpu(ts_model: HookedTransformer):
    cfg = build_runner_cfg(act_store_device="cpu", device="cuda:0")
    activation_store = ActivationsStore.from_config(ts_model.to("cuda:0"), cfg)  # type: ignore
    activations = activation_store.next_batch()
    assert activations[0].device == torch.device("cpu")
    assert activations[1] is not None
    assert activations[1].device == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU to test on.")
def test_activations_store_moves_with_model(ts_model: HookedTransformer):
    # "with_model" resets to default so the second post_init in build_sae_cfg works
    cfg = build_runner_cfg(act_store_device="with_model", device="cuda:0")
    activation_store = ActivationsStore.from_config(ts_model.to("cuda:0"), cfg)  # type: ignore
    activations = activation_store.next_batch()
    assert activations[0].device == torch.device("cpu")
    assert activations[1] is not None
    assert activations[1].device == torch.device("cpu")


def test_get_input_token_device_uses_W_E_for_hooked_transformer(
    ts_model: HookedTransformer,
):
    assert _get_input_token_device(ts_model) == ts_model.W_E.device


def test_get_input_token_device_uses_input_embeddings_for_hf_proxy():
    proxy = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="meta",
    )
    assert _get_input_token_device(proxy) == torch.device("meta")


def test_get_input_token_device_returns_input_embedding_device_when_sharded():
    class FakeShardedHF(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # `lm_head` registers first, so next(parameters()).device would
            # return its device. The input embedding lives elsewhere (meta).
            self.lm_head = torch.nn.Linear(4, 4)
            self._embed = torch.nn.Embedding(8, 4).to_empty(device="meta")

        def get_input_embeddings(self) -> torch.nn.Module:
            return self._embed

    class FakeProxy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeShardedHF()

    proxy = FakeProxy()
    assert _get_input_token_device(proxy) == torch.device("meta")  # type: ignore[arg-type]
    # Sanity: the first parameter is on cpu, so a naive impl would disagree.
    assert next(proxy.parameters()).device == torch.device("cpu")


def test_get_input_token_device_returns_torch_device_when_cfg_device_is_a_string():
    # HookedMamba has no W_E or get_input_embeddings, and stores cfg.device as a str
    class FakeModelWithStrCfgDevice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = SimpleNamespace(device="meta")
            self.linear = torch.nn.Linear(4, 4)

    device = _get_input_token_device(FakeModelWithStrCfgDevice())  # type: ignore[arg-type]
    assert device == torch.device("meta")


@requires_hooked_transformer
def test_activations_store_get_activations_works_with_hooked_mamba():
    model = load_model(
        model_class_name="HookedMamba",
        model_name="state-spaces/mamba-130m",
        device="cpu",
    )
    hook_name = "blocks.1.hook_ssm_input"
    cfg = build_runner_cfg(
        model_class_name="HookedMamba",
        hook_name=hook_name,
        d_in=1536,
        context_size=8,
        store_batch_size_prompts=2,
    )
    dataset = Dataset.from_list([{"text": "hello world, this is a test"}] * 10)
    store = ActivationsStore.from_config(model, cfg, override_dataset=dataset)
    batch = store.get_batch_tokens()

    activations = store.get_activations(batch)

    _, cache = model.run_with_cache(batch, names_filter=[hook_name])
    assert_close(activations, cache[hook_name], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU to test on.")
def test_get_batch_tokens_can_skip_model_device_transfer(ts_model: HookedTransformer):
    cfg = build_runner_cfg(act_store_device="cpu", device="cuda:0")
    activation_store = ActivationsStore.from_config(ts_model.to("cuda:0"), cfg)  # type: ignore

    batch_on_model = activation_store.get_batch_tokens(batch_size=2)
    batch_on_store = activation_store.get_batch_tokens(
        batch_size=2,
        move_to_model_device=False,
    )

    assert batch_on_model.device == torch.device("cuda:0")
    assert batch_on_store.device == torch.device("cpu")


def test_activations_store___iterate_tokenized_sequences__yields_concat_and_batched_sequences(
    ts_model: HookedTransformer,
):
    tokenizer = ts_model.tokenizer
    assert tokenizer is not None
    cfg = build_runner_cfg(prepend_bos=True, context_size=5)
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
    )
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    iterator = activation_store._iterate_tokenized_sequences()

    # Build expected using hf_to_tokens for v4/v5 consistency
    tok1 = hf_to_tokens(ts_model, "hello world1", prepend_bos=False)
    tok2 = hf_to_tokens(ts_model, "hello world2", prepend_bos=False)
    tok3 = hf_to_tokens(ts_model, "hello world3", prepend_bos=False)
    expected = [
        tokenizer.bos_token_id,
        *tok1,
        tokenizer.bos_token_id,
        *tok2,
        tokenizer.bos_token_id,
        *tok3,
    ]
    assert next(iterator).tolist() == expected[:5]


def test_activations_store___iterate_tokenized_sequences__yields_sequences_of_context_size(
    ts_model: HookedTransformer,
):
    tokenizer = ts_model.tokenizer
    assert tokenizer is not None
    cfg = build_runner_cfg(prepend_bos=True, context_size=5)
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    for toks in activation_store._iterate_tokenized_sequences():
        assert toks.shape == (5,)


def test_activations_store___iterate_tokenized_sequences__works_with_huggingface_models():
    hf_model = load_model(
        model_class_name="AutoModelForCausalLM",
        model_name="gpt2",
        device="cpu",
    )
    cfg = build_runner_cfg(prepend_bos=True, context_size=5)
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )
    activation_store = ActivationsStore.from_config(
        hf_model, cfg, override_dataset=dataset
    )
    for toks in activation_store._iterate_tokenized_sequences():
        assert toks.shape == (5,)


# We expect the code to work for context_size being less than or equal to the
# length of the dataset
@pytest.mark.parametrize(
    "context_size, expected_error",
    [(5, RuntimeWarning), (10, None), (15, ValueError)],
)
def test_activations_store__errors_on_context_size_mismatch(
    ts_model: HookedTransformer, context_size: int, expected_error: ValueError | None
):
    tokenizer = ts_model.tokenizer
    assert tokenizer is not None
    cfg = build_runner_cfg(prepend_bos=True, context_size=context_size)
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )
    pretokenize_cfg = PretokenizeRunnerConfig(context_size=10, num_proc=1)
    tokenized_dataset = pretokenize_dataset(dataset, tokenizer, cfg=pretokenize_cfg)

    # This context_size should raise an error or a warning if it mismatches the dataset size
    if expected_error is ValueError:
        with pytest.raises(expected_error):
            ActivationsStore.from_config(
                ts_model, cfg, override_dataset=tokenized_dataset
            )
    elif expected_error is RuntimeWarning:
        # If the context_size is smaller than the dataset size we should output a RuntimeWarning
        with pytest.warns(expected_error):
            ActivationsStore.from_config(
                ts_model, cfg, override_dataset=tokenized_dataset
            )
    else:
        # If the context_size is equal to the dataset size the function should pass
        ActivationsStore.from_config(ts_model, cfg, override_dataset=tokenized_dataset)


def test_activations_store__errors_on_negative_context_size():
    with pytest.raises(ValueError):
        # We should raise an error when the context_size is negative
        build_runner_cfg(prepend_bos=True, context_size=-1)


def test_activations_store___iterate_tokenized_sequences__yields_identical_results_with_and_without_pretokenizing(
    ts_model: HookedTransformer,
):
    tokenizer = ts_model.tokenizer
    assert tokenizer is not None
    cfg = build_runner_cfg(prepend_bos=True, context_size=5)
    dataset = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )
    pretokenize_cfg = PretokenizeRunnerConfig(
        context_size=5,
        num_proc=1,
        shuffle=False,
        begin_batch_token="bos",
        sequence_separator_token="bos",
    )
    tokenized_dataset = pretokenize_dataset(dataset, tokenizer, cfg=pretokenize_cfg)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    tokenized_activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=tokenized_dataset
    )
    seqs = [seq.tolist() for seq in activation_store._iterate_tokenized_sequences()]
    pretok_seqs = [
        seq.tolist()
        for seq in tokenized_activation_store._iterate_tokenized_sequences()
    ]
    assert seqs == pretok_seqs


def test_activation_store__errors_if_neither_dataset_nor_dataset_path(
    ts_model: HookedTransformer,
):
    cfg = build_runner_cfg(dataset_path="")

    example_ds = Dataset.from_list(
        [
            {"text": "hello world1"},
            {"text": "hello world2"},
            {"text": "hello world3"},
        ]
        * 20
    )

    ActivationsStore.from_config(ts_model, cfg, override_dataset=example_ds)

    with pytest.raises(ValueError):
        ActivationsStore.from_config(ts_model, cfg, override_dataset=None)


def test_validate_pretokenized_dataset_tokenizer_errors_if_the_tokenizer_doesnt_match_the_model():
    ds_path = "chanind/openwebtext-gpt2"
    model_tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
    assert model_tokenizer is not None
    with pytest.raises(ValueError):
        validate_pretokenized_dataset_tokenizer(ds_path, model_tokenizer)


def test_validate_pretokenized_dataset_tokenizer_runs_successfully_if_tokenizers_match(
    ts_model: HookedTransformer,
):
    ds_path = "chanind/openwebtext-gpt2"
    model_tokenizer = ts_model.tokenizer
    assert model_tokenizer is not None
    validate_pretokenized_dataset_tokenizer(ds_path, model_tokenizer)


def test_validate_pretokenized_dataset_tokenizer_does_nothing_if_the_dataset_is_not_created_by_sae_lens(
    ts_model: HookedTransformer,
):
    ds_path = "apollo-research/monology-pile-uncopyrighted-tokenizer-gpt2"
    model_tokenizer = ts_model.tokenizer
    assert model_tokenizer is not None
    validate_pretokenized_dataset_tokenizer(ds_path, model_tokenizer)


def test_validate_pretokenized_dataset_tokenizer_does_nothing_if_the_dataset_path_doesnt_exist(
    ts_model: HookedTransformer,
):
    ds_path = "blah/nonsense-1234"
    model_tokenizer = ts_model.tokenizer
    assert model_tokenizer is not None
    validate_pretokenized_dataset_tokenizer(ds_path, model_tokenizer)


def test_activations_store_respects_position_offsets(ts_model: HookedTransformer):
    cfg = build_runner_cfg(
        context_size=10,
        seqpos_slice=(2, 8),  # Only consider positions 2 to 7 (inclusive)
    )
    dataset = Dataset.from_list(
        [
            {"text": "This is a test sentence for slicing."},
        ]
        * 100
    )

    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )

    batch = activation_store.get_batch_tokens(1)
    activations = activation_store.get_activations(batch)

    assert batch.shape == (1, 10)  # Full context size
    assert activations.shape == (1, 6, cfg.sae.d_in)  # Only 6 positions (2 to 7)


def test_activations_store_save(ts_model: HookedTransformer):
    cfg = build_runner_cfg()
    activation_store = ActivationsStore.from_config(ts_model, cfg)
    with tempfile.NamedTemporaryFile() as temp_file:
        activation_store.save(temp_file.name)
        assert os.path.exists(temp_file.name)
        state_dict = load_file(temp_file.name)
        assert isinstance(state_dict, dict)
        assert "n_dataset_processed" in state_dict


def test_activations_store_save_and_restore_from_checkpoint(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    cfg = build_runner_cfg(disable_concat_sequences=True)
    activation_store = ActivationsStore.from_config(ts_model, cfg)

    for _ in range(300):
        activation_store.next_batch()
    assert activation_store.n_dataset_processed > 0
    activation_store.save_to_checkpoint(tmp_path)

    new_activation_store = ActivationsStore.from_config(ts_model, cfg)
    new_activation_store.load_from_checkpoint(tmp_path)
    assert (
        new_activation_store.n_dataset_processed == activation_store.n_dataset_processed
    )
    next_tokens = next(activation_store.iterable_sequences)
    next_tokens_new = next(new_activation_store.iterable_sequences)
    assert torch.allclose(next_tokens, next_tokens_new)


def test_cached_bfloat16_activations_filter_exact_token_ids(tmp_path: Path):
    hook_name = "blocks.0.hook_resid_post"
    cache_path = tmp_path / "activations"
    Dataset.from_dict(
        {hook_name: [[[1.0], [2.0]]], "token_ids": [[256, 257]]},
        features=Features(
            {
                hook_name: Array2D((2, 1), "float32"),
                "token_ids": Sequence(Value("int32"), length=2),
            }
        ),
    ).save_to_disk(str(cache_path))
    store = ActivationsStore(
        model=HookedRootModule(),
        dataset=None,
        streaming=False,
        hook_name=hook_name,
        hook_head_index=None,
        context_size=2,
        d_in=1,
        n_sequences_in_buffer=1,
        total_training_tokens=2,
        store_batch_size_prompts=1,
        train_batch_size_tokens=1,
        prepend_bos=False,
        normalize_activations="none",
        device=torch.device("cpu"),
        dtype="bfloat16",
        cached_activations_path=str(cache_path),
        exclude_special_tokens=torch.tensor([256]),
    )

    filtered = store.get_filtered_llm_batch()
    torch.testing.assert_close(filtered, torch.tensor([[2.0]], dtype=torch.bfloat16))

    _, token_ids = store.get_raw_llm_batch()
    assert token_ids is not None
    torch.testing.assert_close(token_ids, torch.tensor([256, 257]))


def test_cached_activations_store_resumes_from_the_checkpointed_row(tmp_path: Path):
    hook_name = "blocks.0.hook_resid_post"
    cache_path = tmp_path / "activations"
    n_rows = 6
    Dataset.from_dict(
        {
            hook_name: [[[float(row)], [float(row)]] for row in range(n_rows)],
            "token_ids": [[row, row] for row in range(n_rows)],
        },
        features=Features(
            {
                hook_name: Array2D((2, 1), "float32"),
                "token_ids": Sequence(Value("int32"), length=2),
            }
        ),
    ).save_to_disk(str(cache_path))

    def build_store() -> ActivationsStore:
        return ActivationsStore(
            model=HookedRootModule(),
            dataset=None,
            streaming=False,
            hook_name=hook_name,
            hook_head_index=None,
            context_size=2,
            d_in=1,
            n_sequences_in_buffer=1,
            total_training_tokens=2 * n_rows,
            store_batch_size_prompts=1,
            train_batch_size_tokens=1,
            prepend_bos=False,
            normalize_activations="none",
            device=torch.device("cpu"),
            dtype="float32",
            cached_activations_path=str(cache_path),
        )

    store = build_store()
    for _ in range(4):
        store.get_raw_llm_batch()
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    store.save_to_checkpoint(checkpoint_path)
    expected_acts, expected_token_ids = store.get_raw_llm_batch()

    resumed_store = build_store()
    resumed_store.load_from_checkpoint(checkpoint_path)
    resumed_acts, resumed_token_ids = resumed_store.get_raw_llm_batch()

    assert expected_token_ids is not None
    assert resumed_token_ids is not None
    torch.testing.assert_close(expected_acts, torch.tensor([[4.0], [4.0]]))
    torch.testing.assert_close(resumed_acts, expected_acts)
    torch.testing.assert_close(resumed_token_ids, expected_token_ids)


@pytest.fixture(params=[False, True], ids=["map-style", "streaming"])
def pretokenized_store(request: pytest.FixtureRequest) -> ActivationsStore:
    dataset = Dataset.from_dict({"tokens": [[i, i + 1] for i in range(0, 32, 2)]})
    model = HookedRootModule()
    model.register_parameter("dummy", torch.nn.Parameter(torch.empty(0)))
    cfg = build_runner_cfg(
        streaming=request.param,
        context_size=2,
        d_in=1,
        training_tokens=16,
        store_batch_size_prompts=2,
        train_batch_size_tokens=1,
        n_sequences_in_buffer=2,
        activations_mixing_fraction=0.0,
    )
    return ActivationsStore.from_config(
        model,
        cfg,
        override_dataset=dataset.to_iterable_dataset() if cfg.streaming else dataset,
    )


def test_reset_input_dataset_replays_tokens(pretokenized_store: ActivationsStore):
    first_batch = pretokenized_store.get_batch_tokens()
    pretokenized_store.get_batch_tokens()
    assert pretokenized_store.n_dataset_processed > 0

    pretokenized_store.reset_input_dataset()

    torch.testing.assert_close(pretokenized_store.get_batch_tokens(), first_batch)
    assert pretokenized_store.state_dict()["n_dataset_processed"].item() == 1


def test_shuffle_input_dataset_restarts_token_iterator(
    pretokenized_store: ActivationsStore,
):
    for seed in (42, 7):
        dataset = pretokenized_store.dataset
        assert isinstance(dataset, (Dataset, IterableDataset))
        if isinstance(dataset, IterableDataset):
            shuffled = dataset.shuffle(seed=seed, buffer_size=8)
        else:
            shuffled = dataset.shuffle(seed=seed)
        expected = torch.stack(
            [torch.as_tensor(row["tokens"]) for row in islice(shuffled, 2)]
        )

        pretokenized_store.shuffle_input_dataset(seed=seed, buffer_size=8)

        torch.testing.assert_close(pretokenized_store.get_batch_tokens(), expected)
        assert pretokenized_store.n_dataset_processed == 1


@pytest.mark.parametrize("operation", ["reset", "shuffle"])
def test_reset_or_shuffle_input_dataset_discards_buffered_activations(
    pretokenized_store: ActivationsStore,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
):
    monkeypatch.setattr(
        pretokenized_store,
        "get_activations",
        lambda tokens: tokens.float().unsqueeze(-1),
    )
    torch.testing.assert_close(pretokenized_store.next_batch(), torch.tensor([[0.0]]))
    old_loader = pretokenized_store._dataloader

    if operation == "reset":
        pretokenized_store.reset_input_dataset()
    else:
        pretokenized_store.shuffle_input_dataset(seed=42, buffer_size=8)

    dataset = pretokenized_store.dataset
    assert isinstance(dataset, (Dataset, IterableDataset))
    first_token = next(iter(dataset))["tokens"][0]
    torch.testing.assert_close(
        pretokenized_store.next_batch(), torch.tensor([[float(first_token)]])
    )
    assert pretokenized_store._dataloader is not old_loader


def test_reset_input_dataset_preserves_cached_activations_dataloader(
    pretokenized_store: ActivationsStore,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        pretokenized_store,
        "get_activations",
        lambda tokens: tokens.float().unsqueeze(-1),
    )
    pretokenized_store.next_batch()
    old_loader = pretokenized_store._dataloader
    assert old_loader is not None
    pretokenized_store.cached_activation_dataset = Dataset.from_dict({"x": [0]})

    pretokenized_store.reset_input_dataset()

    assert pretokenized_store._dataloader is old_loader


def test_activations_store_llm_batch_contains_token_ids(ts_model: HookedTransformer):
    """Test that the LLM batch contains both activations and token IDs."""
    cfg = build_runner_cfg(context_size=3, store_batch_size_prompts=5)
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)

    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    acts, token_ids = store.get_raw_llm_batch()

    assert acts.shape == (15, 64)  # (batch_size x context_size, d_in)
    assert token_ids is not None
    assert token_ids.shape == (15,)  # (batch_size x context_size,)

    expected_tokens = set(ts_model.to_tokens("hello world").squeeze().tolist())  # type: ignore
    assert set(token_ids.tolist()) == expected_tokens


@torch.no_grad()
def test_activations_store_storage_buffer_excludes_special_tokens(
    ts_model: HookedTransformer,
):
    hook_name = "blocks.0.hook_resid_post"
    base_cfg = build_runner_cfg(
        exclude_special_tokens=False,
        context_size=5,
        store_batch_size_prompts=2,
        hook_name=hook_name,
    )
    cfg = build_runner_cfg(
        exclude_special_tokens=True,
        context_size=5,
        store_batch_size_prompts=2,
        hook_name=hook_name,
    )
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    _, cache = ts_model.run_with_cache(dataset[0]["text"])
    bos_act = cache[hook_name][0, 0]
    store_base = ActivationsStore.from_config(
        ts_model, base_cfg, override_dataset=dataset
    )
    store_exclude_special_tokens = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    store_base_it = store_base._iterate_filtered_activations()
    store_exclude_special_tokens_it = (
        store_exclude_special_tokens._iterate_filtered_activations()
    )

    assert next(store_base_it).shape[0] == 10
    assert next(store_exclude_special_tokens_it).shape[0] < 10

    # bos act should be in the base buffer, but not in the exclude special tokens buffer
    assert (next(store_base_it).squeeze() - bos_act).abs().sum(
        dim=-1
    ).min().item() == pytest.approx(0.0, abs=1e-5)
    assert (next(store_exclude_special_tokens_it).squeeze() - bos_act).abs().sum(
        dim=-1
    ).min().item() != pytest.approx(0.0, abs=1e-5)


@torch.no_grad()
def test_activations_next_batch_excludes_special_tokens(
    ts_model: HookedTransformer,
):
    hook_name = "blocks.0.hook_resid_post"
    base_cfg = build_runner_cfg(
        exclude_special_tokens=False,
        context_size=5,
        store_batch_size_prompts=2,
        hook_name=hook_name,
        train_batch_size_tokens=5,
    )
    cfg = build_runner_cfg(
        exclude_special_tokens=True,
        context_size=5,
        store_batch_size_prompts=2,
        hook_name=hook_name,
        train_batch_size_tokens=5,
    )
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    _, cache = ts_model.run_with_cache(dataset[0]["text"])
    bos_act = cache[hook_name][0, 0]
    store_base = ActivationsStore.from_config(
        ts_model, base_cfg, override_dataset=dataset
    )
    store_exclude_special_tokens = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    batch_base = store_base.next_batch()
    batch_exclude_special_tokens = store_exclude_special_tokens.next_batch()
    assert batch_base.shape[0] == 5
    assert batch_exclude_special_tokens.shape[0] == 5

    # bos act should be in the base batch, but not in the exclude special tokens batch
    assert (batch_base.squeeze() - bos_act).abs().sum(
        dim=-1
    ).min().item() == pytest.approx(0.0, abs=1e-5)
    assert (batch_exclude_special_tokens.squeeze() - bos_act).abs().sum(
        dim=-1
    ).min().item() != pytest.approx(0.0, abs=1e-5)


def test_filter_buffer_acts_no_filtering():
    """Test that _filter_buffer_acts returns original activations when no filtering needed."""
    activations = torch.randn(10, 5)  # 10 tokens, 5 features
    tokens = None
    exclude_tokens = None

    filtered = _filter_buffer_acts((activations, tokens), exclude_tokens)

    assert_close(filtered, activations)


def test_filter_buffer_acts_with_filtering():
    """Test that _filter_buffer_acts correctly filters out specified tokens."""
    activations = torch.tensor(
        [
            [1.0, 2.0],  # token 0
            [3.0, 4.0],  # token 1
            [5.0, 6.0],  # token 2
            [7.0, 8.0],  # token 3
        ]
    )
    tokens = torch.tensor([0, 1, 0, 2])
    exclude_tokens = torch.tensor([0, 2])  # Filter out tokens 0 and 2

    filtered = _filter_buffer_acts((activations, tokens), exclude_tokens)

    expected = torch.tensor([[3.0, 4.0]])  # Only token 1 remains
    assert_close(filtered, expected)


def test_filter_buffer_acts_no_matches():
    """Test that _filter_buffer_acts handles case where no tokens match exclusion list."""
    activations = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tokens = torch.tensor([0, 1])
    exclude_tokens = torch.tensor([2, 3])  # No matches

    filtered = _filter_buffer_acts((activations, tokens), exclude_tokens)

    assert_close(filtered, activations)  # All tokens kept


def test_filter_buffer_acts_all_filtered():
    """Test that _filter_buffer_acts handles case where all tokens are filtered."""
    activations = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    tokens = torch.tensor([0, 0])
    exclude_tokens = torch.tensor([0])  # All tokens filtered

    filtered = _filter_buffer_acts((activations, tokens), exclude_tokens)

    assert filtered.shape[0] == 0  # Empty tensor returned
    assert filtered.shape[1] == activations.shape[1]  # Feature dimension preserved


def test_activations_store_get_batch_tokens_disable_concat_sequences(
    ts_model: HookedTransformer,
):
    cfg = build_runner_cfg(
        context_size=5,
        disable_concat_sequences=True,
        store_batch_size_prompts=2,
        n_sequences_in_buffer=2,
    )

    dataset = Dataset.from_list(
        [
            {"text": "short"},  # this gets ignored
            {"text": "hello world this is long enough"},
            {"text": "another longer sequence for testing"},
        ]
    )

    activation_store = ActivationsStore.from_config(
        ts_model, cfg=cfg, override_dataset=dataset
    )

    batch_tokens = activation_store.get_batch_tokens()
    assert batch_tokens.shape == (2, cfg.context_size)

    tokenizer = ts_model.tokenizer
    # get pyright checks to pass
    assert tokenizer is not None

    # Since prepend_bos=True (the default), we expect BOS token at the start
    bos_token_id = tokenizer.bos_token_id
    assert bos_token_id is not None

    tok1 = hf_to_tokens(ts_model, "hello world this is long enough", prepend_bos=False)
    tok2 = hf_to_tokens(
        ts_model, "another longer sequence for testing", prepend_bos=False
    )
    expected_tokens_1 = [bos_token_id] + tok1[: cfg.context_size - 1]
    expected_tokens_2 = [bos_token_id] + tok2[: cfg.context_size - 1]
    assert batch_tokens[0].tolist() == expected_tokens_1
    assert batch_tokens[1].tolist() == expected_tokens_2


def test_activations_store_get_batch_tokens_disable_concat_sequences_no_bos(
    ts_model: HookedTransformer,
):
    """Test disable_concat_sequences with prepend_bos=False"""
    cfg = build_runner_cfg(
        context_size=5,
        disable_concat_sequences=True,
        prepend_bos=False,  # Explicitly disable BOS
        store_batch_size_prompts=2,
        n_sequences_in_buffer=2,
    )

    dataset = Dataset.from_list(
        [
            {"text": "short"},  # this gets ignored
            {"text": "hello world this is long enough"},
            {"text": "another longer sequence for testing"},
        ]
    )

    activation_store = ActivationsStore.from_config(
        ts_model, cfg=cfg, override_dataset=dataset
    )

    batch_tokens = activation_store.get_batch_tokens()
    assert batch_tokens.shape == (2, cfg.context_size)

    tokenizer = ts_model.tokenizer
    assert tokenizer is not None

    # With prepend_bos=False, should NOT have BOS token
    tok1 = hf_to_tokens(ts_model, "hello world this is long enough", prepend_bos=False)
    tok2 = hf_to_tokens(
        ts_model, "another longer sequence for testing", prepend_bos=False
    )
    expected_tokens_1 = tok1[: cfg.context_size]
    expected_tokens_2 = tok2[: cfg.context_size]
    assert batch_tokens[0].tolist() == expected_tokens_1
    assert batch_tokens[1].tolist() == expected_tokens_2


def test_activations_store_get_batch_tokens_no_sequence_separator_token(
    ts_model: HookedTransformer,
):
    cfg = build_runner_cfg(
        sequence_separator_token=None,
        context_size=8,
        store_batch_size_prompts=1,
    )

    dataset = Dataset.from_list([{"text": "hi"}, {"text": "bye"}] * 10)

    activations_store = ActivationsStore.from_config(
        ts_model, cfg=cfg, override_dataset=dataset
    )
    batch_tokens = activations_store.get_batch_tokens()

    tokenizer = ts_model.tokenizer
    # get pyright checks to pass
    assert tokenizer is not None

    encoded_text = tokenizer.encode("hi")

    # there's no BOS between sequences, where it would usually be
    assert batch_tokens[0, 1 + len(encoded_text)] != tokenizer.bos_token_id


def test_activations_store_from_sae_defaults_to_context_size_from_sae_config(
    ts_model: HookedTransformer, gpt2_res_jb_l4_sae: SAE[StandardSAEConfig]
):
    gpt2_res_jb_l4_sae.cfg.metadata.context_size = 1234
    store = ActivationsStore.from_sae(
        model=ts_model,
        sae=gpt2_res_jb_l4_sae,
        dataset="NeelNanda/c4-10k",
    )
    assert store.context_size == 1234


def test_activations_store_from_sae_uses_sequence_settings_from_sae_metadata(
    ts_model: HookedTransformer, gpt2_res_jb_l4_sae: SAE[StandardSAEConfig]
):
    dataset = Dataset.from_list([{"text": "hello world"}] * 10)
    metadata = gpt2_res_jb_l4_sae.cfg.metadata

    def build_store(**kwargs: Any) -> ActivationsStore:
        return ActivationsStore.from_sae(
            model=ts_model, sae=gpt2_res_jb_l4_sae, dataset=dataset, **kwargs
        )

    assert "sequence_separator_token" not in metadata
    store = build_store()
    assert store.sequence_separator_token == "bos"
    assert store.disable_concat_sequences is False

    metadata.sequence_separator_token = None
    metadata.disable_concat_sequences = True
    store = build_store()
    assert store.sequence_separator_token is None
    assert store.disable_concat_sequences is True

    store = build_store(sequence_separator_token="eos", disable_concat_sequences=False)
    assert store.sequence_separator_token == "eos"
    assert store.disable_concat_sequences is False


def test_activations_store_from_sae_n_batches_in_buffer_deprecated_usage(
    ts_model: HookedTransformer, gpt2_res_jb_l4_sae: SAE[StandardSAEConfig]
):
    dataset = Dataset.from_list([{"text": "hello world"}] * 10)
    with pytest.warns(
        DeprecationWarning, match="Use 'n_sequences_in_buffer' instead"
    ) as record:
        store = ActivationsStore.from_sae(
            model=ts_model,
            sae=gpt2_res_jb_l4_sae,
            dataset=dataset,
            n_batches_in_buffer=6,
        )
    assert record[0].filename == __file__
    assert store.n_sequences_in_buffer == 6
    with pytest.warns(DeprecationWarning, match="Use 'n_sequences_in_buffer' instead"):
        assert store.n_batches_in_buffer == 6


def _has_dataset_size_warning(recwarn: pytest.WarningsRecorder) -> bool:
    return any("multiple training epochs" in str(w.message) for w in recwarn)


# rows have 10 tokens, but only the first 8 fit in the context
@pytest.mark.parametrize(
    ("seqpos_slice", "usable_tokens"), [((None,), 20 * 8), ((2, -1), 20 * 5)]
)
def test_activations_store_warns_only_if_pretokenized_dataset_is_short_of_training_tokens(
    recwarn: pytest.WarningsRecorder,
    seqpos_slice: tuple[int | None, ...],
    usable_tokens: int,
):
    model: Any = boot_bridge_copy(TINYSTORIES_MODEL)
    dataset = Dataset.from_list([{"tokens": list(range(10))}] * 20)
    cfg = build_runner_cfg(
        context_size=8, seqpos_slice=seqpos_slice, training_tokens=usable_tokens
    )

    ActivationsStore.from_config(model, cfg, override_dataset=dataset)
    assert not _has_dataset_size_warning(recwarn)

    cfg.training_tokens = usable_tokens + 1
    with pytest.warns(
        match=rf"\({usable_tokens}\).*\({usable_tokens + 1}\).*multiple training epochs"
    ):
        ActivationsStore.from_config(model, cfg, override_dataset=dataset)


def test_activations_store_warns_about_untokenized_dataset_only_once_it_runs_out(
    recwarn: pytest.WarningsRecorder,
):
    model: Any = boot_bridge_copy(TINYSTORIES_MODEL)
    dataset = Dataset.from_list([{"text": "hello world " * 50}] * 20)
    cfg = build_runner_cfg(
        hook_name="blocks.0.mlp.hook_out",
        context_size=8,
        training_tokens=100,
        store_batch_size_prompts=2,
        n_sequences_in_buffer=4,
        train_batch_size_tokens=16,
    )

    store = ActivationsStore.from_config(model, cfg, override_dataset=dataset)
    assert not _has_dataset_size_warning(recwarn)

    with pytest.warns(match="All samples in the training dataset have been exhausted"):
        for _ in range(200):
            store.next_batch()


def test_activations_store_from_sae_checks_dataset_size_only_if_total_tokens_is_set(
    recwarn: pytest.WarningsRecorder, gpt2_res_jb_l4_sae: SAE[StandardSAEConfig]
):
    model: Any = boot_bridge_copy(TINYSTORIES_MODEL)
    dataset = Dataset.from_list([{"tokens": list(range(8))}] * 20)

    def build_store(**kwargs: Any) -> ActivationsStore:
        return ActivationsStore.from_sae(
            model=model,
            sae=gpt2_res_jb_l4_sae,
            dataset=dataset,
            context_size=8,
            **kwargs,
        )

    build_store()
    build_store(total_tokens=20 * 8)
    assert not _has_dataset_size_warning(recwarn)

    with pytest.warns(match="multiple training epochs"):
        build_store(total_tokens=20 * 8 + 1)


def test_activations_store_from_sae_allows_null_context_size_with_override(
    ts_model: HookedTransformer, gpt2_res_jb_l4_sae: SAE[StandardSAEConfig]
):
    gpt2_res_jb_l4_sae.cfg.metadata.context_size = None
    custom_context_size = 256

    store = ActivationsStore.from_sae(
        model=ts_model,
        sae=gpt2_res_jb_l4_sae,
        dataset="NeelNanda/c4-10k",
        context_size=custom_context_size,
    )

    assert store.context_size == custom_context_size


def test_activations_store_detects_conversation_column_with_chat_formatting(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    dataset = Dataset.from_list([{"conversation": conversation}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    assert store.tokens_column == "conversation"
    assert store.use_chat_formatting is True
    assert store.is_dataset_tokenized is False


def test_activations_store_detects_messages_column_with_chat_formatting(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    conversation = [
        {"role": "user", "content": "Hello"},
    ]
    dataset = Dataset.from_list([{"messages": conversation}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    assert store.tokens_column == "messages"


def test_activations_store_chat_formatting_falls_back_to_text_column(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    with pytest.warns(match="Falling back to 'text' column"):
        store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    assert store.tokens_column == "text"


def test_activations_store_chat_formatting_tokenizes_conversations(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    dataset = Dataset.from_list([{"conversation": conversation}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)

    tokens = store.get_batch_tokens(batch_size=1)
    assert tokens.shape == (1, 10)

    # Verify the chat template was actually applied
    decoded = ts_model.tokenizer.decode(tokens[0])  # type: ignore
    assert "<|user|>" in decoded


def test_activations_store_chat_formatting_wraps_text_as_user_message(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    with pytest.warns(match="Falling back to 'text' column"):
        store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)

    tokens = store.get_batch_tokens(batch_size=1)
    assert tokens.shape == (1, 10)

    decoded = ts_model.tokenizer.decode(tokens[0])  # type: ignore
    assert "<|user|>" in decoded


def test_activations_store_detects_conversations_column_with_chat_formatting(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    conversation = [
        {"role": "user", "content": "Hello"},
    ]
    dataset = Dataset.from_list([{"conversations": conversation}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    store = ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)
    assert store.tokens_column == "conversations"


def test_activations_store_chat_formatting_errors_with_no_valid_column(
    ts_model: HookedTransformer,
):
    ts_model.tokenizer.chat_template = (  # type: ignore
        "{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
        "{% endfor %}"
    )

    dataset = Dataset.from_list([{"other_column": "value"}] * 100)
    cfg = build_runner_cfg(use_chat_formatting=True, context_size=10)

    with pytest.raises(ValueError, match="must have a 'conversation'"):
        ActivationsStore.from_config(ts_model, cfg, override_dataset=dataset)


def test_activations_store_loads_a_local_pretokenized_dataset_path(
    ts_model: HookedTransformer, tmp_path: Path
):
    dataset = Dataset.from_dict(
        {"input_ids": [list(range(i, i + 6)) for i in range(40)]}
    )
    dataset.to_parquet(str(tmp_path / "train.parquet"))
    cfg = build_runner_cfg(
        dataset_path=str(tmp_path),
        is_dataset_tokenized=True,
        context_size=6,
        store_batch_size_prompts=4,
    )

    store = ActivationsStore.from_config(ts_model, cfg)

    assert store.is_dataset_tokenized
    assert store.get_batch_tokens().tolist() == [
        list(range(i, i + 6)) for i in range(4)
    ]


def test_validate_pretokenized_dataset_tokenizer_checks_the_metadata_of_a_local_dataset(
    ts_model: HookedTransformer, tmp_path: Path
):
    model_tokenizer = ts_model.tokenizer
    assert model_tokenizer is not None
    (tmp_path / "sae_lens.json").write_text('{"tokenizer_name": "facebook/opt-125m"}')
    with pytest.raises(ValueError, match="does not match model tokenizer"):
        validate_pretokenized_dataset_tokenizer(str(tmp_path), model_tokenizer)
