from __future__ import annotations

import functools
import json
import os
import warnings
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import datasets
import torch
from datasets import Dataset, IterableDataset, load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, HFValidationError
from requests import HTTPError
from safetensors.torch import load_file, save_file
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from typing_extensions import deprecated

from sae_lens import logger
from sae_lens.config import (
    CacheActivationsRunnerConfig,
    HfDataset,
    LanguageModelSAERunnerConfig,
)
from sae_lens.constants import ACTIVATIONS_STORE_STATE_FILENAME
from sae_lens.pretokenize_runner import get_special_token_from_cfg
from sae_lens.saes.sae import SAE, T_SAE_CONFIG, T_TRAINING_SAE_CONFIG
from sae_lens.tokenization_and_batching import (
    concat_and_batch_sequences,
    tokenize_with_chat_template,
)
from sae_lens.training.mixing_buffer import (
    mixing_buffer,
    multi_hook_concat_split_iter,
)
from sae_lens.transformer_lens_compat import HookedRootModule
from sae_lens.util import (
    extract_stop_at_layer_from_tlens_hook_name,
    get_special_token_ids,
    str_to_dtype,
)

F = TypeVar("F", bound=Callable[..., Any])

# Sentinel for arguments where None is already a meaningful value
_FROM_SAE_METADATA: Any = object()

_N_BATCHES_IN_BUFFER_DEPRECATION = (
    "'n_batches_in_buffer' is deprecated and will be removed in v7.0.0. Use "
    "'n_sequences_in_buffer' instead: it has always set the number of sequences "
    "in the activation buffer, not the number of batches."
)


def _accept_deprecated_n_batches_in_buffer(func: F) -> F:
    """
    Accept the deprecated `n_batches_in_buffer` keyword as `n_sequences_in_buffer`.

    Only for `__init__`, where `n_sequences_in_buffer` is a required positional
    parameter. The other constructors declare the deprecated keyword explicitly.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if "n_batches_in_buffer" in kwargs:
            warnings.warn(
                _N_BATCHES_IN_BUFFER_DEPRECATION, DeprecationWarning, stacklevel=2
            )
            kwargs["n_sequences_in_buffer"] = kwargs.pop("n_batches_in_buffer")
        return func(*args, **kwargs)

    return cast(F, wrapper)


# TODO: Make an activation store config class to be consistent with the rest of the code.
class ActivationsStore:
    """
    Class for streaming tokens and generating and storing activations
    while training SAEs.
    """

    model: HookedRootModule
    dataset: HfDataset | None
    cached_activations_path: str | None
    cached_activation_dataset: Dataset | None = None
    tokens_column: Literal[
        "tokens",
        "input_ids",
        "text",
        "problem",
        "conversation",
        "conversations",
        "messages",
    ]
    hook_name: str
    hook_head_index: int | None
    _dataloader: Iterator[Any] | None = None
    exclude_special_tokens: torch.Tensor | None = None
    device: torch.device

    # Multi-hook mode: populated by `from_config_multi_hook`. None means
    # single-hook mode. When set, `get_multi_hook_activations` and
    # `get_multi_hook_data_loader` are usable; the single-hook surface
    # (`__iter__`/`__next__`/`get_activations`) still works on the canonical
    # hook (`hook_names[0]`) but should not be relied on by multi-hook callers.
    _hook_names: list[str] | None = None
    _hook_d_ins: dict[str, int] | None = None
    _hook_head_indices: dict[str, int | None]

    @classmethod
    def from_cache_activations(
        cls,
        model: HookedRootModule,
        cfg: CacheActivationsRunnerConfig,
    ) -> ActivationsStore:
        """
        Public api to create an ActivationsStore from a cached activations dataset.
        """
        return cls(
            cached_activations_path=cfg.new_cached_activations_path,
            dtype=cfg.dtype,
            hook_name=cfg.hook_name,
            context_size=cfg.context_size,
            d_in=cfg.d_in,
            n_sequences_in_buffer=cfg.n_seq_in_buffer,
            total_training_tokens=cfg.training_tokens,
            store_batch_size_prompts=cfg.model_batch_size,  # get_buffer
            train_batch_size_tokens=cfg.model_batch_size,  # dataloader
            seqpos_slice=cfg.seqpos_slice,
            device=torch.device(cfg.device),  # since we're sending these to SAE
            # NOOP
            prepend_bos=False,
            hook_head_index=None,
            dataset=None,
            streaming=False,
            model=model,
            normalize_activations="none",
            model_kwargs=None,
            autocast_lm=False,
            dataset_trust_remote_code=None,
            exclude_special_tokens=None,
        )

    @classmethod
    def from_config(
        cls,
        model: HookedRootModule,
        cfg: LanguageModelSAERunnerConfig[T_TRAINING_SAE_CONFIG]
        | CacheActivationsRunnerConfig,
        override_dataset: HfDataset | None = None,
    ) -> ActivationsStore:
        if isinstance(cfg, CacheActivationsRunnerConfig):
            return cls.from_cache_activations(model, cfg)

        cached_activations_path = cfg.cached_activations_path
        # set cached_activations_path to None if we're not using cached activations
        if (
            isinstance(cfg, LanguageModelSAERunnerConfig)
            and not cfg.use_cached_activations
        ):
            cached_activations_path = None

        if override_dataset is None and cfg.dataset_path == "":
            raise ValueError(
                "You must either pass in a dataset or specify a dataset_path in your configutation."
            )

        assert cfg.act_store_device is not None  # set in cfg.__post_init__
        device = torch.device(cfg.act_store_device)
        exclude_special_tokens = cfg.exclude_special_tokens
        if exclude_special_tokens is False:
            exclude_special_tokens = None
        if exclude_special_tokens is True:
            exclude_special_tokens = get_special_token_ids(model.tokenizer)  # type: ignore
        if exclude_special_tokens is not None:
            exclude_special_tokens = torch.tensor(
                exclude_special_tokens, dtype=torch.long, device=device
            )
        return cls(
            model=model,
            dataset=override_dataset or cfg.dataset_path,
            streaming=cfg.streaming,
            hook_name=cfg.hook_name,
            hook_head_index=cfg.hook_head_index,
            context_size=cfg.context_size,
            d_in=cfg.d_in
            if isinstance(cfg, CacheActivationsRunnerConfig)
            else cfg.sae.d_in,
            n_sequences_in_buffer=cfg.n_sequences_in_buffer,
            total_training_tokens=cfg.training_tokens,
            store_batch_size_prompts=cfg.store_batch_size_prompts,
            train_batch_size_tokens=cfg.train_batch_size_tokens,
            prepend_bos=cfg.prepend_bos,
            normalize_activations=cfg.sae.normalize_activations,
            device=device,
            dtype=cfg.dtype,
            cached_activations_path=cached_activations_path,
            model_kwargs=cfg.model_kwargs,
            autocast_lm=cfg.autocast_lm,
            dataset_trust_remote_code=cfg.dataset_trust_remote_code,
            seqpos_slice=cfg.seqpos_slice,
            exclude_special_tokens=exclude_special_tokens,
            disable_concat_sequences=cfg.disable_concat_sequences,
            sequence_separator_token=cfg.sequence_separator_token,
            activations_mixing_fraction=cfg.activations_mixing_fraction,
            use_chat_formatting=cfg.use_chat_formatting,
        )

    @classmethod
    def from_sae(
        cls,
        model: HookedRootModule,
        sae: SAE[T_SAE_CONFIG],
        dataset: HfDataset | str,
        dataset_trust_remote_code: bool = False,
        context_size: int | None = None,
        streaming: bool = True,
        store_batch_size_prompts: int = 8,
        # Same default as LanguageModelSAERunnerConfig
        n_sequences_in_buffer: int = 64,
        train_batch_size_tokens: int = 4096,
        # Only used to warn if the dataset is too small. None skips the check
        total_tokens: int | None = None,
        device: str = "cpu",
        # These default to the values the SAE was trained with, if known
        disable_concat_sequences: bool | None = None,
        sequence_separator_token: int
        | Literal["bos", "eos", "sep"]
        | None = _FROM_SAE_METADATA,
        n_batches_in_buffer: int
        | None = None,  # deprecated alias for n_sequences_in_buffer
    ) -> ActivationsStore:
        if n_batches_in_buffer is not None:
            warnings.warn(
                _N_BATCHES_IN_BUFFER_DEPRECATION, DeprecationWarning, stacklevel=2
            )
            n_sequences_in_buffer = n_batches_in_buffer
        if context_size is None:
            context_size = sae.cfg.metadata.context_size
        if sae.cfg.metadata.hook_name is None:
            raise ValueError("hook_name is required")
        if context_size is None:
            raise ValueError("context_size is required")
        if sae.cfg.metadata.prepend_bos is None:
            raise ValueError("prepend_bos is required")
        if disable_concat_sequences is None:
            disable_concat_sequences = bool(sae.cfg.metadata.disable_concat_sequences)
        if sequence_separator_token is _FROM_SAE_METADATA:
            # None is a valid value here, so only fall back to "bos" if it's not set
            sequence_separator_token = sae.cfg.metadata.get(
                "sequence_separator_token", "bos"
            )
        return cls(
            model=model,
            dataset=dataset,
            d_in=sae.cfg.d_in,
            hook_name=sae.cfg.metadata.hook_name,
            hook_head_index=sae.cfg.metadata.hook_head_index,
            context_size=context_size,
            prepend_bos=sae.cfg.metadata.prepend_bos,
            streaming=streaming,
            store_batch_size_prompts=store_batch_size_prompts,
            train_batch_size_tokens=train_batch_size_tokens,
            n_sequences_in_buffer=n_sequences_in_buffer,
            total_training_tokens=total_tokens,
            normalize_activations=sae.cfg.normalize_activations,
            dataset_trust_remote_code=dataset_trust_remote_code,
            dtype=sae.cfg.dtype,
            device=torch.device(device),
            seqpos_slice=sae.cfg.metadata.seqpos_slice or (None,),
            disable_concat_sequences=disable_concat_sequences,
            sequence_separator_token=sequence_separator_token,
        )

    @classmethod
    def from_config_multi_hook(
        cls,
        model: HookedRootModule,
        *,
        dataset: HfDataset | str,
        hook_names: list[str],
        hook_d_ins: dict[str, int],
        hook_head_indices: dict[str, int | None] | None = None,
        streaming: bool = True,
        context_size: int = 128,
        # Same default as LanguageModelSAERunnerConfig
        n_sequences_in_buffer: int = 64,
        total_training_tokens: int = 2_000_000,
        store_batch_size_prompts: int = 32,
        train_batch_size_tokens: int = 4096,
        prepend_bos: bool = True,
        normalize_activations: str = "none",
        device: torch.device | str = "cpu",
        dtype: str = "float32",
        model_kwargs: dict[str, Any] | None = None,
        autocast_lm: bool = False,
        dataset_trust_remote_code: bool | None = None,
        seqpos_slice: tuple[int | None, ...] = (None,),
        exclude_special_tokens: torch.Tensor | None = None,
        disable_concat_sequences: bool = False,
        sequence_separator_token: int | Literal["bos", "eos", "sep"] | None = "bos",
        activations_mixing_fraction: float = 0.5,
        use_chat_formatting: bool = False,
        n_batches_in_buffer: int
        | None = None,  # deprecated alias for n_sequences_in_buffer
    ) -> ActivationsStore:
        """
        Construct a multi-hook ActivationsStore that captures activations at
        multiple hook points from a single LLM forward pass.

        `hook_d_ins` maps each unique hook name to the d_in expected at that
        hook (after head-index slicing, if any). All SAEs sharing a hook in V1
        must agree on `hook_head_index` and `d_in`.

        Cached activations are not supported in multi-hook mode in V1.
        """
        if n_batches_in_buffer is not None:
            warnings.warn(
                _N_BATCHES_IN_BUFFER_DEPRECATION, DeprecationWarning, stacklevel=2
            )
            n_sequences_in_buffer = n_batches_in_buffer
        if not hook_names:
            raise ValueError("hook_names must be non-empty")

        unique_hook_names = list(dict.fromkeys(hook_names))

        missing = [h for h in unique_hook_names if h not in hook_d_ins]
        if missing:
            raise ValueError(f"hook_d_ins missing entries for {missing}")

        head_indices = hook_head_indices or {}
        canonical = unique_hook_names[0]
        torch_device = torch.device(device) if isinstance(device, str) else device

        store = cls(
            model=model,
            dataset=dataset,
            streaming=streaming,
            hook_name=canonical,
            hook_head_index=head_indices.get(canonical),
            context_size=context_size,
            d_in=hook_d_ins[canonical],
            n_sequences_in_buffer=n_sequences_in_buffer,
            total_training_tokens=total_training_tokens,
            store_batch_size_prompts=store_batch_size_prompts,
            train_batch_size_tokens=train_batch_size_tokens,
            prepend_bos=prepend_bos,
            normalize_activations=normalize_activations,
            device=torch_device,
            dtype=dtype,
            cached_activations_path=None,
            model_kwargs=model_kwargs,
            autocast_lm=autocast_lm,
            dataset_trust_remote_code=dataset_trust_remote_code,
            seqpos_slice=seqpos_slice,
            exclude_special_tokens=exclude_special_tokens,
            disable_concat_sequences=disable_concat_sequences,
            sequence_separator_token=sequence_separator_token,
            activations_mixing_fraction=activations_mixing_fraction,
            use_chat_formatting=use_chat_formatting,
        )
        store._hook_names = unique_hook_names
        store._hook_d_ins = dict(hook_d_ins)
        store._hook_head_indices = dict(head_indices)
        return store

    @_accept_deprecated_n_batches_in_buffer
    def __init__(
        self,
        model: HookedRootModule,
        dataset: HfDataset | str | None,
        streaming: bool,
        hook_name: str,
        hook_head_index: int | None,
        context_size: int,
        d_in: int,
        n_sequences_in_buffer: int,
        total_training_tokens: int | None,
        store_batch_size_prompts: int,
        train_batch_size_tokens: int,
        prepend_bos: bool,
        normalize_activations: str,
        device: torch.device,
        dtype: str,
        cached_activations_path: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        autocast_lm: bool = False,
        dataset_trust_remote_code: bool | None = None,
        seqpos_slice: tuple[int | None, ...] = (None,),
        exclude_special_tokens: torch.Tensor | None = None,
        disable_concat_sequences: bool = False,
        sequence_separator_token: int | Literal["bos", "eos", "sep"] | None = "bos",
        activations_mixing_fraction: float = 0.5,
        use_chat_formatting: bool = False,
    ):
        self.model = model
        if model_kwargs is None:
            model_kwargs = {}
        self.model_kwargs = model_kwargs
        self.dataset = (
            load_dataset(
                dataset,
                split="train",
                streaming=streaming,  # type: ignore
                trust_remote_code=dataset_trust_remote_code,  # type: ignore
            )
            if isinstance(dataset, str)
            else dataset
        )

        self.hook_name = hook_name
        self.hook_head_index = hook_head_index
        self.context_size = context_size
        self.d_in = d_in
        self.n_sequences_in_buffer = n_sequences_in_buffer
        self.total_training_tokens = total_training_tokens
        self.store_batch_size_prompts = store_batch_size_prompts
        self.train_batch_size_tokens = train_batch_size_tokens
        self.prepend_bos = prepend_bos
        self.normalize_activations = normalize_activations
        self.device = torch.device(device)
        self.dtype = str_to_dtype(dtype)
        self.cached_activations_path = cached_activations_path
        self.autocast_lm = autocast_lm
        self.seqpos_slice = seqpos_slice
        self.training_context_size = len(range(context_size)[slice(*seqpos_slice)])
        self.exclude_special_tokens = exclude_special_tokens
        self.disable_concat_sequences = disable_concat_sequences
        self.sequence_separator_token: int | Literal["bos", "eos", "sep"] | None = (
            sequence_separator_token
        )
        self.activations_mixing_fraction = activations_mixing_fraction
        self.use_chat_formatting = use_chat_formatting
        self._hook_head_indices = {}

        self.n_dataset_processed = 0

        # Cached activations are read straight from disk, so there is no dataset to
        # inspect or iterate and the tokenization checks below don't apply.
        if self.dataset is None:
            if self.cached_activations_path is None:
                raise ValueError(
                    "Either dataset or cached_activations_path must be provided."
                )
            self.cached_activation_dataset = self.load_cached_activation_dataset()
            return

        # Check if dataset is tokenized
        dataset_sample = next(iter(self.dataset))

        # check if it's tokenized
        if self.use_chat_formatting:
            self.is_dataset_tokenized = False
            if "conversation" in dataset_sample:
                self.tokens_column = "conversation"
            elif "conversations" in dataset_sample:
                self.tokens_column = "conversations"
            elif "messages" in dataset_sample:
                self.tokens_column = "messages"
            elif "text" in dataset_sample:
                warnings.warn(
                    "use_chat_formatting is True but no conversation column found. "
                    "Falling back to 'text' column and wrapping as user messages.",
                    stacklevel=2,
                )
                self.tokens_column = "text"
            else:
                raise ValueError(
                    "Dataset must have a 'conversation', 'conversations', 'messages', or 'text' column "
                    "when use_chat_formatting is True."
                )
        elif "tokens" in dataset_sample:
            self.is_dataset_tokenized = True
            self.tokens_column = "tokens"
        elif "input_ids" in dataset_sample:
            self.is_dataset_tokenized = True
            self.tokens_column = "input_ids"
        elif "text" in dataset_sample:
            self.is_dataset_tokenized = False
            self.tokens_column = "text"
        elif "problem" in dataset_sample:
            self.is_dataset_tokenized = False
            self.tokens_column = "problem"
        else:
            raise ValueError(
                "Dataset must have a 'tokens', 'input_ids', 'text', or 'problem' column."
            )
        if self.is_dataset_tokenized:
            ds_context_size = len(dataset_sample[self.tokens_column])  # type: ignore
            if ds_context_size < self.context_size:
                raise ValueError(
                    f"""pretokenized dataset has context_size {ds_context_size}, but the provided context_size is {self.context_size}.
                    The context_size {ds_context_size} is expected to be larger than or equal to the provided context size {self.context_size}."""
                )
            if self.context_size != ds_context_size:
                warnings.warn(
                    f"""pretokenized dataset has context_size {ds_context_size}, but the provided context_size is {self.context_size}. Some data will be discarded in this case.""",
                    RuntimeWarning,
                )
            # Warn if the dataset has fewer tokens than training needs. Untokenized datasets skip this
            # check, since we don't know their token count yet. They warn if they run out in training.
            if isinstance(dataset, Dataset) and total_training_tokens is not None:
                n_tokens = len(dataset) * self.training_context_size
                if n_tokens < total_training_tokens:
                    warnings.warn(
                        f"The training dataset contains fewer tokens ({n_tokens}) than the number of tokens required by your training configuration ({total_training_tokens}). This will result in multiple training epochs and some tokens being used more than once."
                    )
            # TODO: investigate if this can work for iterable datasets, or if this is even worthwhile as a perf improvement
            if hasattr(self.dataset, "set_format"):
                self.dataset.set_format(type="torch", columns=[self.tokens_column])  # type: ignore

            if (
                isinstance(dataset, str)
                and hasattr(model, "tokenizer")
                and model.tokenizer is not None
            ):
                validate_pretokenized_dataset_tokenizer(
                    dataset_path=dataset,
                    model_tokenizer=model.tokenizer,  # type: ignore
                )
        else:
            warnings.warn(
                "Dataset is not tokenized. Pre-tokenizing will improve performance and allows for more control over special tokens. See https://decoderesearch.github.io/SAELens/training_saes/#pretokenizing-datasets for more info."
            )

        self.iterable_sequences = self._iterate_tokenized_sequences()

        self.cached_activation_dataset = self.load_cached_activation_dataset()

        # TODO add support for "mixed loading" (ie use cache until you run out, then switch over to streaming from HF)

    @property
    @deprecated(
        "'n_batches_in_buffer' is deprecated and will be removed in v7.0.0. Use "
        "'n_sequences_in_buffer' instead: it has always been the number of sequences in "
        "the activation buffer, not the number of batches."
    )
    def n_batches_in_buffer(self) -> int:
        return self.n_sequences_in_buffer

    def _iterate_raw_dataset(
        self,
    ) -> Generator[torch.Tensor | list[int] | str | list[dict[str, Any]], None, None]:
        """
        Helper to iterate over the dataset while incrementing n_dataset_processed
        """
        assert self.dataset is not None
        for row in self.dataset:
            # typing datasets is difficult
            yield row[self.tokens_column]  # type: ignore
            self.n_dataset_processed += 1

    def _iterate_raw_dataset_tokens(self) -> Generator[torch.Tensor, None, None]:
        """
        Helper to create an iterator which tokenizes raw text from the dataset on the fly
        """
        if self.use_chat_formatting:
            tokenizer = getattr(self.model, "tokenizer", None)
            if tokenizer is None:
                raise ValueError(
                    "Model must have a tokenizer when use_chat_formatting is True"
                )
            for row in self._iterate_raw_dataset():
                if isinstance(row, str):
                    conversation: list[dict[str, Any]] = [
                        {"role": "user", "content": row}
                    ]
                else:
                    conversation = cast(list[dict[str, Any]], row)
                tokens = tokenize_with_chat_template(conversation, tokenizer).to(
                    self.device
                )
                yield tokens
            return

        for row in self._iterate_raw_dataset():
            tokens = (
                self.model.to_tokens(
                    row,
                    truncate=False,
                    move_to_device=False,  # we move to device below
                    prepend_bos=False,
                )  # type: ignore
                .squeeze(0)
                .to(self.device)
            )
            if len(tokens.shape) != 1:
                raise ValueError(f"tokens.shape should be 1D but was {tokens.shape}")
            yield tokens

    def _iterate_tokenized_sequences(self) -> Generator[torch.Tensor, None, None]:
        """
        Generator which iterates over full sequence of context_size tokens
        """
        # If the datset is pretokenized, we will slice the dataset to the length of the context window if needed. Otherwise, no further processing is needed.
        # We assume that all necessary BOS/EOS/SEP tokens have been added during pretokenization.
        if self.is_dataset_tokenized:
            for row in self._iterate_raw_dataset():
                yield torch.tensor(
                    row[
                        : self.context_size
                    ],  # If self.context_size = None, this line simply returns the whole row
                    dtype=torch.long,
                    device=self.device,
                    requires_grad=False,
                )
        # If the dataset isn't tokenized, we'll tokenize, concat, and batch on the fly
        else:
            tokenizer = getattr(self.model, "tokenizer", None)
            bos_token_id = None if tokenizer is None else tokenizer.bos_token_id

            yield from concat_and_batch_sequences(
                tokens_iterator=self._iterate_raw_dataset_tokens(),
                context_size=self.context_size,
                begin_batch_token_id=(bos_token_id if self.prepend_bos else None),
                begin_sequence_token_id=None,
                sequence_separator_token_id=get_special_token_from_cfg(
                    self.sequence_separator_token, tokenizer
                )
                if tokenizer is not None
                else None,
                disable_concat_sequences=self.disable_concat_sequences,
            )

    def load_cached_activation_dataset(self) -> Dataset | None:
        """
        Load the cached activation dataset from disk.

        - If cached_activations_path is set, returns Huggingface Dataset else None
        - Checks that the loaded dataset has current has activations for hooks in config and that shapes match.
        """
        if self.cached_activations_path is None:
            return None

        assert self.cached_activations_path is not None  # keep pyright happy
        # Sanity check: does the cache directory exist?
        if not os.path.exists(self.cached_activations_path):
            raise FileNotFoundError(
                f"Cache directory {self.cached_activations_path} does not exist. "
                "Consider double-checking your dataset, model, and hook names."
            )

        # ---
        # Actual code
        activations_dataset = datasets.load_from_disk(self.cached_activations_path)
        columns = [self.hook_name]
        if "token_ids" in activations_dataset.column_names:
            columns.append("token_ids")
        # No dtype here: it would also apply to token_ids, and e.g. bfloat16 can't
        # represent token IDs above 256 exactly. Activations are cast per batch.
        activations_dataset.set_format(
            type="torch", columns=columns, device=self.device
        )
        self.current_row_idx = 0  # idx to load next batch from
        # ---

        assert isinstance(activations_dataset, Dataset)

        # multiple in hooks future
        if not set([self.hook_name]).issubset(activations_dataset.column_names):
            raise ValueError(
                f"loaded dataset does not include hook activations, got {activations_dataset.column_names}"
            )

        if activations_dataset.features[self.hook_name].shape != (
            self.training_context_size,
            self.d_in,
        ):
            raise ValueError(
                f"Given dataset of shape {activations_dataset.features[self.hook_name].shape} does not match context_size ({self.training_context_size}) and d_in ({self.d_in})"
            )

        return activations_dataset

    def shuffle_input_dataset(self, seed: int, buffer_size: int = 1):
        """
        This applies a shuffle to the huggingface dataset that is the input to the activations store. This
        also shuffles the shards of the dataset, which is especially useful for evaluating on different
        sections of very large streaming datasets. Buffer size is only relevant for streaming datasets.
        The default buffer_size of 1 means that only the shard will be shuffled; larger buffer sizes will
        additionally shuffle individual elements within the shard.
        """
        assert self.dataset is not None
        if isinstance(self.dataset, IterableDataset):
            self.dataset = self.dataset.shuffle(seed=seed, buffer_size=buffer_size)
        else:
            self.dataset = self.dataset.shuffle(seed=seed)
        self.reset_input_dataset()

    def reset_input_dataset(self):
        """Restart token reads and clear the store's live activation buffer."""
        assert self.dataset is not None
        self.iterable_sequences = self._iterate_tokenized_sequences()
        self.n_dataset_processed = 0
        if self.cached_activation_dataset is None:
            self._dataloader = None

    def get_batch_tokens(
        self,
        batch_size: int | None = None,
        raise_at_epoch_end: bool = False,
        move_to_model_device: bool = True,
    ):
        """
        Streams a batch of tokens from a dataset.

        If raise_at_epoch_end is true we will reset the dataset at the end of each epoch and raise a StopIteration. Otherwise we will reset silently.
        """
        if not batch_size:
            batch_size = self.store_batch_size_prompts
        sequences = []
        # the sequences iterator yields fully formed tokens of size context_size, so we just need to cat these into a batch
        for _ in range(batch_size):
            try:
                sequences.append(next(self.iterable_sequences))
            except StopIteration:
                self.iterable_sequences = self._iterate_tokenized_sequences()
                if raise_at_epoch_end:
                    raise StopIteration(
                        f"Ran out of tokens in dataset after {self.n_dataset_processed} samples, beginning the next epoch."
                    )
                sequences.append(next(self.iterable_sequences))

        batch_tokens = torch.stack(sequences, dim=0)
        if move_to_model_device:
            return batch_tokens.to(_get_input_token_device(self.model))
        return batch_tokens

    @torch.no_grad()
    def get_activations(self, batch_tokens: torch.Tensor):
        """
        Returns activations of shape (batches, context, num_layers, d_in)

        d_in may result from a concatenated head dimension.
        """
        with torch.autocast(
            device_type=_get_input_token_device(self.model).type,
            dtype=torch.bfloat16,
            enabled=self.autocast_lm,
        ):
            layerwise_activations_cache = self.model.run_with_cache(
                batch_tokens,
                names_filter=[self.hook_name],
                stop_at_layer=extract_stop_at_layer_from_tlens_hook_name(
                    self.hook_name
                ),
                prepend_bos=False,
                **self.model_kwargs,
            )[1]

        layerwise_activations = layerwise_activations_cache[self.hook_name][
            :, slice(*self.seqpos_slice)
        ]

        n_batches, n_context = layerwise_activations.shape[:2]

        stacked_activations = torch.zeros(
            (n_batches, n_context, self.d_in), device=self.device
        )

        if self.hook_head_index is not None:
            stacked_activations[:, :] = layerwise_activations[
                :, :, self.hook_head_index
            ]
        elif layerwise_activations.ndim > 3:  # if we have a head dimension
            try:
                stacked_activations[:, :] = layerwise_activations.view(
                    n_batches, n_context, -1
                )
            except RuntimeError as e:
                logger.error(f"Error during view operation: {e}")
                logger.info("Attempting to use reshape instead...")
                stacked_activations[:, :] = layerwise_activations.reshape(
                    n_batches, n_context, -1
                )
        else:
            stacked_activations[:, :] = layerwise_activations

        return stacked_activations

    def _load_raw_llm_batch_from_cached(
        self,
        raise_on_epoch_end: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
    ]:
        """
        Loads a batch of activations from `cached_activation_dataset`

        The dataset has columns for each hook_name,
        each containing activations of shape (context_size, d_in).

        raises StopIteration
        """
        assert self.cached_activation_dataset is not None
        context_size = self.training_context_size
        batch_size = self.store_batch_size_prompts
        d_in = self.d_in

        # In future, could be a list of multiple hook names
        if self.hook_name not in self.cached_activation_dataset.column_names:
            raise ValueError(
                f"Missing columns in dataset. Expected {self.hook_name}, "
                f"got {self.cached_activation_dataset.column_names}."
            )

        if self.current_row_idx > len(self.cached_activation_dataset) - batch_size:
            self.current_row_idx = 0
            if raise_on_epoch_end:
                raise StopIteration

        ds_slice = self.cached_activation_dataset[
            self.current_row_idx : self.current_row_idx + batch_size
        ]
        # Load activations for each hook.
        # Usually faster to first slice dataset then pick column
        acts_buffer = ds_slice[self.hook_name].to(self.dtype)
        if acts_buffer.shape != (batch_size, context_size, d_in):
            raise ValueError(
                f"acts_buffer has shape {acts_buffer.shape}, "
                f"but expected ({batch_size}, {context_size}, {d_in})."
            )

        self.current_row_idx += batch_size
        acts_buffer = acts_buffer.reshape(batch_size * context_size, d_in)

        if "token_ids" not in self.cached_activation_dataset.column_names:
            return acts_buffer, None

        token_ids_buffer = ds_slice["token_ids"].long()
        if token_ids_buffer.shape != (batch_size, context_size):
            raise ValueError(
                f"token_ids_buffer has shape {token_ids_buffer.shape}, "
                f"but expected ({batch_size}, {context_size})."
            )
        token_ids_buffer = token_ids_buffer.reshape(batch_size * context_size)
        return acts_buffer, token_ids_buffer

    @torch.no_grad()
    def get_raw_llm_batch(
        self,
        raise_on_epoch_end: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Loads the next batch of activations from the LLM and returns it.

        If raise_on_epoch_end is True, when the dataset is exhausted it will
        automatically refill the dataset and then raise a StopIteration so that
        the caller has a chance to react.

        Returns:
            Tuple of (activations, token_ids) where activations has shape
            (batch_size * context_size, d_in) and token_ids has shape
            (batch_size * context_size,).
        """
        d_in = self.d_in

        if self.cached_activation_dataset is not None:
            return self._load_raw_llm_batch_from_cached(raise_on_epoch_end)

        # get_batch_tokens already returns tokens on the model's input device.
        batch_tokens = self.get_batch_tokens(raise_at_epoch_end=raise_on_epoch_end)
        activations = self.get_activations(batch_tokens).to(self.device)

        # handle seqpos_slice, this is done for activations in get_activations
        batch_tokens = batch_tokens[:, slice(*self.seqpos_slice)]

        # reshape from (batch, context, d_in) to (batch * context, d_in)
        activations = activations.reshape(-1, d_in)
        # tokens come from the LLM device; move them alongside activations so
        # downstream filtering (e.g. exclude_special_tokens) lives on one device.
        token_ids = batch_tokens.reshape(-1).to(self.device)

        return activations, token_ids

    def get_filtered_llm_batch(
        self,
        raise_on_epoch_end: bool = False,
    ) -> torch.Tensor:
        """
        Get a batch of LLM activations with special tokens filtered out.
        """
        return _filter_buffer_acts(
            self.get_raw_llm_batch(raise_on_epoch_end=raise_on_epoch_end),
            self.exclude_special_tokens,
        )

    def _iterate_filtered_activations(self) -> Generator[torch.Tensor, None, None]:
        """
        Iterate over filtered LLM activation batches.
        """
        while True:
            try:
                yield self.get_filtered_llm_batch(raise_on_epoch_end=True)
            except StopIteration:
                warnings.warn(
                    "All samples in the training dataset have been exhausted, beginning new epoch."
                )
                try:
                    yield self.get_filtered_llm_batch()
                except StopIteration:
                    raise ValueError(
                        "Unable to fill buffer after starting new epoch. Dataset may be too small."
                    )

    def get_data_loader(
        self,
    ) -> Iterator[Any]:
        """
        Return an auto-refilling stream of filtered and mixed activations.
        """
        return mixing_buffer(
            buffer_size=self.n_sequences_in_buffer * self.training_context_size,
            batch_size=self.train_batch_size_tokens,
            activations_loader=self._iterate_filtered_activations(),
            mix_fraction=self.activations_mixing_fraction,
        )

    def next_batch(self) -> torch.Tensor:
        """Get next batch, updating buffer if needed."""
        return self.__next__()

    # ActivationsStore should be an iterator
    def __next__(self) -> torch.Tensor:
        if self._dataloader is None:
            self._dataloader = self.get_data_loader()
        return next(self._dataloader)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    @torch.no_grad()
    def get_multi_hook_activations(
        self, batch_tokens: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Multi-hook variant of `get_activations`.

        Captures activations at every hook in `self._hook_names` from a single
        LLM forward pass and returns a dict[hook_name, (batch, context, d_in_h)].
        """
        if self._hook_names is None or self._hook_d_ins is None:
            raise RuntimeError(
                "get_multi_hook_activations requires the store to be constructed "
                "via from_config_multi_hook"
            )
        stops = [
            extract_stop_at_layer_from_tlens_hook_name(h) for h in self._hook_names
        ]
        stop_at_layer: int | None = (
            None
            if any(s is None for s in stops)
            else max(s for s in stops if s is not None)
        )

        with torch.autocast(
            device_type=_get_input_token_device(self.model).type,
            dtype=torch.bfloat16,
            enabled=self.autocast_lm,
        ):
            cache = self.model.run_with_cache(
                batch_tokens,
                names_filter=list(self._hook_names),
                stop_at_layer=stop_at_layer,
                prepend_bos=False,
                **self.model_kwargs,
            )[1]

        out: dict[str, torch.Tensor] = {}
        for h in self._hook_names:
            layerwise = cache[h][:, slice(*self.seqpos_slice)]
            n_batches, n_context = layerwise.shape[:2]
            head_idx = self._hook_head_indices.get(h)
            if head_idx is not None:
                stacked = layerwise[:, :, head_idx]
            elif layerwise.ndim > 3:
                stacked = layerwise.reshape(n_batches, n_context, -1)
            else:
                stacked = layerwise
            out[h] = stacked
        return out

    def _get_filtered_multi_hook_llm_batch(
        self, raise_on_epoch_end: bool = False
    ) -> dict[str, torch.Tensor]:
        """Multi-hook analog of `get_filtered_llm_batch`. Same special-token mask applied across all hooks."""
        batch_tokens = self.get_batch_tokens(raise_at_epoch_end=raise_on_epoch_end)
        activations_dict = self.get_multi_hook_activations(batch_tokens)
        sliced_tokens = batch_tokens[:, slice(*self.seqpos_slice)]

        flat: dict[str, torch.Tensor] = {
            h: t.to(self.device).reshape(-1, t.shape[-1])
            for h, t in activations_dict.items()
        }
        token_ids = sliced_tokens.reshape(-1).to(self.device)

        if self.exclude_special_tokens is None:
            return flat
        keep_mask = ~torch.isin(token_ids, self.exclude_special_tokens)
        return {h: t[keep_mask] for h, t in flat.items()}

    def _iterate_filtered_multi_hook_activations(
        self,
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        while True:
            try:
                yield self._get_filtered_multi_hook_llm_batch(raise_on_epoch_end=True)
            except StopIteration:
                warnings.warn(
                    "All samples in the training dataset have been exhausted, beginning new epoch."
                )
                try:
                    yield self._get_filtered_multi_hook_llm_batch()
                except StopIteration:
                    raise ValueError(
                        "Unable to fill buffer after starting new epoch. Dataset may be too small."
                    )

    def get_multi_hook_data_loader(
        self,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """
        Auto-refilling stream of filtered, mixed multi-hook activations.

        Yields `dict[hook_name, (train_batch_size_tokens, d_in_h)]` per call,
        with token alignment across hooks preserved by a single shared shuffle
        permutation in the underlying mixing buffer.
        """
        if self._hook_names is None:
            raise RuntimeError(
                "get_multi_hook_data_loader requires the store to be constructed "
                "via from_config_multi_hook"
            )
        return multi_hook_concat_split_iter(
            buffer_size=self.n_sequences_in_buffer * self.training_context_size,
            batch_size=self.train_batch_size_tokens,
            activations_loader=self._iterate_filtered_multi_hook_activations(),
            hook_names=list(self._hook_names),
            mix_fraction=self.activations_mixing_fraction,
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        state = {"n_dataset_processed": torch.tensor(self.n_dataset_processed)}
        if self.cached_activation_dataset is not None:
            state["current_row_idx"] = torch.tensor(self.current_row_idx)
        return state

    def save(self, file_path: str):
        """save the state dict to a file in safetensors format"""
        save_file(self.state_dict(), file_path)

    def save_to_checkpoint(self, checkpoint_path: str | Path):
        """Save the state dict to a checkpoint path"""
        self.save(str(Path(checkpoint_path) / ACTIVATIONS_STORE_STATE_FILENAME))

    def load_from_checkpoint(self, checkpoint_path: str | Path):
        """Load the state dict from a checkpoint path"""
        self.load(str(Path(checkpoint_path) / ACTIVATIONS_STORE_STATE_FILENAME))

    def load(self, file_path: str):
        """Load the state dict from a file in safetensors format"""

        state_dict = load_file(file_path)

        if (
            "current_row_idx" in state_dict
            and self.cached_activation_dataset is not None
        ):
            self.current_row_idx = int(state_dict["current_row_idx"].item())

        if "n_dataset_processed" in state_dict:
            target_n_dataset_processed = state_dict["n_dataset_processed"].item()

            # Only fast-forward if needed

            if target_n_dataset_processed > self.n_dataset_processed:
                logger.info(
                    "Fast-forwarding through dataset samples to match checkpoint position"
                )
                samples_to_skip = target_n_dataset_processed - self.n_dataset_processed

                pbar = tqdm(
                    total=samples_to_skip,
                    desc="Fast-forwarding through dataset",
                    leave=False,
                )
                while target_n_dataset_processed > self.n_dataset_processed:
                    start = self.n_dataset_processed
                    try:
                        # Just consume and ignore the values to fast-forward
                        next(self.iterable_sequences)
                    except StopIteration:
                        logger.warning(
                            "Dataset exhausted during fast-forward. Resetting dataset."
                        )
                        self.iterable_sequences = self._iterate_tokenized_sequences()
                    pbar.update(self.n_dataset_processed - start)
                pbar.close()


def validate_pretokenized_dataset_tokenizer(
    dataset_path: str, model_tokenizer: PreTrainedTokenizerBase
) -> None:
    """
    Helper to validate that the tokenizer used to pretokenize the dataset matches the model tokenizer.
    """
    if os.path.exists(dataset_path):
        tokenization_cfg_path = os.path.join(dataset_path, "sae_lens.json")
        if not os.path.isfile(tokenization_cfg_path):
            return
    else:
        try:
            tokenization_cfg_path = hf_hub_download(
                dataset_path, "sae_lens.json", repo_type="dataset"
            )
        except (HfHubHTTPError, HFValidationError):
            return
        if tokenization_cfg_path is None:
            return
    with open(tokenization_cfg_path) as f:
        tokenization_cfg = json.load(f)
    tokenizer_name = tokenization_cfg["tokenizer_name"]
    try:
        ds_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    # if we can't download the specified tokenizer to verify, just continue
    except HTTPError:
        return
    if ds_tokenizer.get_vocab() != model_tokenizer.get_vocab():
        raise ValueError(
            f"Dataset tokenizer {tokenizer_name} does not match model tokenizer {model_tokenizer}."
        )


def _get_input_token_device(model: HookedRootModule) -> torch.device:
    """Return the device where input tokens should be placed.

    For sharded models (HookedTransformer with ``n_devices`` or HF with
    ``device_map``) this is the device hosting the input embedding layer,
    which is not necessarily the "first" device in the shard.
    """
    if hasattr(model, "W_E"):
        return model.W_E.device  # type: ignore
    # HF models (wrapped in HookedProxyLM) expose input embeddings via
    # get_input_embeddings(); use that to find the embedding device under
    # `device_map`.
    underlying = getattr(model, "model", model)
    if hasattr(underlying, "get_input_embeddings"):
        embed = underlying.get_input_embeddings()  # type: ignore
        if embed is not None and hasattr(embed, "weight"):
            return embed.weight.device  # type: ignore
    if hasattr(model, "cfg") and hasattr(model.cfg, "device"):
        # cfg.device can be a string (e.g. HookedMamba), so normalize it
        return torch.device(model.cfg.device)  # type: ignore
    return next(model.parameters()).device  # type: ignore


def _filter_buffer_acts(
    buffer: tuple[torch.Tensor, torch.Tensor | None],
    exclude_tokens: torch.Tensor | None,
) -> torch.Tensor:
    """
    Filter out activations for tokens that are in exclude_tokens.
    """

    activations, tokens = buffer
    if tokens is None or exclude_tokens is None:
        return activations

    mask = torch.isin(tokens, exclude_tokens)
    return activations[~mask]
