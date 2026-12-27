from typing import Any, Callable, Literal, NamedTuple, cast

import torch
import transformers
from packaging.version import Version
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from sae_lens import logger
from sae_lens.transformer_lens_compat import (
    USE_DEFAULT_VALUE,
    HookedRootModule,
    get_tokens_with_bos_removed,
    lm_cross_entropy_loss,
)
from sae_lens.util import str_to_dtype

try:
    from transformer_lens import HookedTransformer
except ImportError:  # removed in transformer-lens 4.0
    HookedTransformer = None

try:
    from transformer_lens.model_bridge.sources.tl_legacy import (  # type: ignore[import-not-found]
        TL_LEGACY_PREFIXES,
    )
    from transformer_lens.tools.model_registry.registry_io import (
        resolve_model_alias,  # type: ignore[attr-defined]
    )
except ImportError:  # added in transformer-lens 4.0
    TL_LEGACY_PREFIXES: tuple[str, ...] = ()

    def resolve_model_alias(model_name: str) -> str | None:  # noqa: ARG001
        return None


# HookedTransformer's weight processing options. TransformerBridge.boot_transformers
# doesn't take them, so boot_transformer_bridge applies them with
# TransformerBridge.process_weights.
_WEIGHT_PROCESSING_KWARGS = (
    "fold_ln",
    "center_writing_weights",
    "center_unembed",
    "fold_value_biases",
    "refactor_factored_attn_matrices",
)


def boot_transformer_bridge(model_name: str, **kwargs: Any) -> TransformerBridge:
    """
    Boot a `TransformerBridge`, accepting HookedTransformer's weight processing kwargs.

    Like `HookedTransformer.from_pretrained_no_processing`, the weights are only
    processed in the ways requested (e.g. by pretrained SAE metadata). The remaining
    kwargs are passed to `TransformerBridge.boot_transformers`, or to
    `TransformerBridge.boot_tl_legacy` for old TransformerLens-format repos.
    """
    processing = {key: kwargs.pop(key, False) for key in _WEIGHT_PROCESSING_KWARGS}
    # Old TransformerLens-format repos (e.g. gelu-2l, NeelNanda/*) have no
    # `model_type` in their config.json, so boot_transformers can't load them
    repo_id = resolve_model_alias(model_name) or model_name
    if repo_id.startswith(TL_LEGACY_PREFIXES):
        bridge = TransformerBridge.boot_tl_legacy(repo_id, **kwargs)  # type: ignore[attr-defined]
    else:
        bridge = TransformerBridge.boot_transformers(model_name, **kwargs)
    if any(processing.values()):
        bridge.process_weights(**processing)
    return bridge


class Output(NamedTuple):
    """Logits and loss, as returned by `HookedTransformer` with `return_type="both"`."""

    logits: torch.Tensor
    loss: torch.Tensor


_HF_TOKENIZER_KWARGS = (
    "trust_remote_code",
    "revision",
    "token",
    "cache_dir",
    "local_files_only",
    "subfolder",
)

_HF_MODEL_KWARGS = (
    "trust_remote_code",
    "revision",
    "token",
    "cache_dir",
    "local_files_only",
    "subfolder",
    "device_map",
    "max_memory",
    "offload_folder",
)

_HF_ONLY_KWARGS = (
    "torch_dtype",
    "device_map",
    "max_memory",
    "offload_folder",
    "subfolder",
    "token",
    "cache_dir",
    "local_files_only",
    "trust_remote_code",
    "revision",
)


def _resolve_hooked_transformer_custom_hf_kwargs(
    hf_model_id: str,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Load custom HF model/tokenizer into `kwargs` and strip HF-only kwargs for HookedTransformer."""
    hf_tok_kwargs = {k: kwargs[k] for k in _HF_TOKENIZER_KWARGS if k in kwargs}
    hf_model_kwargs = {k: kwargs[k] for k in _HF_MODEL_KWARGS if k in kwargs}

    dtype_key = (
        "dtype"
        if Version(transformers.__version__) >= Version("4.56.0")
        else "torch_dtype"
    )
    if "torch_dtype" in kwargs:
        hf_model_kwargs[dtype_key] = kwargs.pop("torch_dtype")
    elif "dtype" in kwargs:
        dtype_val = kwargs["dtype"]
        hf_model_kwargs[dtype_key] = (
            str_to_dtype(dtype_val) if isinstance(dtype_val, str) else dtype_val
        )

    for key in _HF_ONLY_KWARGS:
        kwargs.pop(key, None)

    if kwargs.get("hf_model") is None:
        kwargs["hf_model"] = AutoModelForCausalLM.from_pretrained(
            hf_model_id, **hf_model_kwargs
        )
    if kwargs.get("tokenizer") is None:
        kwargs["tokenizer"] = AutoTokenizer.from_pretrained(
            hf_model_id, **hf_tok_kwargs
        )
    return kwargs


def load_model(
    model_class_name: str,
    model_name: str,
    device: str | torch.device | None = None,
    model_from_pretrained_kwargs: dict[str, Any] | None = None,
    hook_names: list[str] | None = None,
    tl_base_model_name: str | None = None,
) -> HookedRootModule:
    """
    Load a model and wrap it in the appropriate HookedRootModule.

    `hook_names` restricts which submodules `HookedProxyLM` instruments with
    forward hooks. Hooking every submodule is the default but inserts a graph
    break at each hook under `torch.compile`, so for a large HF model that's
    hundreds of fragments. Pass the hook names you actually need (typically
    the SAE's `hook_name`) to keep compile fragments large.

    The param is a no-op for `HookedTransformer`, `TransformerBridge` and
    `HookedMamba`, whose hook points are part of the architecture rather than
    `register_forward_hook` calls.
    """
    kwargs = dict(model_from_pretrained_kwargs or {})
    tl_base_model_name = tl_base_model_name or None

    if "n_devices" in kwargs:
        n_devices = kwargs["n_devices"]
        if n_devices > 1:
            logger.info("MODEL LOADING:")
            logger.info("Setting model device to cuda for d_devices")
            logger.info(f"Will use cuda:0 to cuda:{n_devices-1}")
            device = "cuda"
            logger.info("-------------")

    if model_class_name == "HookedTransformer":
        if HookedTransformer is None:
            raise ValueError(
                "model_class_name='HookedTransformer' requires transformer-lens<4.0, "
                "which removed HookedTransformer. Use model_class_name='TransformerBridge' "
                "or 'AutoModelForCausalLM' instead, or install transformer-lens<4.0."
            )
        if isinstance(kwargs.get("hf_model"), str):
            if not kwargs["hf_model"]:
                raise ValueError("hf_model cannot be an empty string")
            hf_model_id = kwargs.pop("hf_model")
            target_tl_model_name = tl_base_model_name or model_name
            _resolve_hooked_transformer_custom_hf_kwargs(hf_model_id, kwargs)
        elif tl_base_model_name is not None and tl_base_model_name != model_name:
            target_tl_model_name = tl_base_model_name
            _resolve_hooked_transformer_custom_hf_kwargs(model_name, kwargs)
        else:
            target_tl_model_name = model_name
        return HookedTransformer.from_pretrained_no_processing(
            model_name=target_tl_model_name, device=device, **kwargs
        )
    if model_class_name == "TransformerBridge":
        # TransformerBridge rejects `device` together with `device_map`, since
        # `device_map` already says where the weights go
        if kwargs.get("device_map") is not None:
            device = None
        bridge = boot_transformer_bridge(model_name, device=device, **kwargs)
        # TransformerBridge isn't a HookedRootModule subclass, but provides the same
        # hook API (hook_dict, run_with_cache, run_with_hooks, ...)
        return cast(HookedRootModule, bridge)
    if model_class_name == "HookedMamba":
        if HookedTransformer is None:
            raise ValueError(
                "model_class_name='HookedMamba' requires transformer-lens<4.0, since "
                "mamba-lens is built on HookedTransformer, which transformer-lens 4.0 removed."
            )
        try:
            from mamba_lens import HookedMamba
        except ImportError:  # pragma: no cover
            raise ValueError(
                "mamba-lens must be installed to work with mamba models. This can be added with `pip install sae-lens[mamba]`"
            )
        # HookedMamba has incorrect typing information, so we need to cast the type here
        return cast(
            HookedRootModule,
            HookedMamba.from_pretrained(model_name, device=cast(Any, device), **kwargs),
        )
    if model_class_name == "AutoModelForCausalLM":
        hf_model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        # When the user passes an explicit `device_map`, accelerate has already
        # placed the weights — calling .to(device) afterwards would either
        # error or undo the sharding. `device_map=None` means the user opted
        # out, so treat it the same as not passing the kwarg at all.
        if kwargs.get("device_map") is None:
            hf_model = hf_model.to(device)  # type: ignore
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return HookedProxyLM(hf_model, tokenizer, hook_names=hook_names)

    # pragma: no cover
    raise ValueError(f"Unknown model class: {model_class_name}")


class HookedProxyLM(HookedRootModule):
    """
    A HookedRootModule that wraps a Huggingface AutoModelForCausalLM.

    If `hook_names` is provided, only those submodules get a forward hook.
    Otherwise every submodule is hooked (default; matches historical
    behaviour). Restricting hooks is important for `torch.compile`: each
    forward hook becomes a graph break, so hooking every submodule of a
    large model fragments compilation into hundreds of tiny graphs.
    """

    tokenizer: PreTrainedTokenizerBase
    model: torch.nn.Module

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        hook_names: list[str] | None = None,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self._allowed_hook_names = None if hook_names is None else set(hook_names)
        self.setup()

    # copied and modified from base HookedRootModule
    def setup(self):
        self.mod_dict = {}
        self.named_modules_dict = {}
        self.hook_dict: dict[str, HookPoint] = {}
        allowed = self._allowed_hook_names
        for name, module in self.model.named_modules():
            if name == "":
                continue
            if allowed is not None and name not in allowed:
                continue

            hook_point = HookPoint()
            hook_point.name = name  # type: ignore

            module.register_forward_hook(get_hook_fn(hook_point))

            self.hook_dict[name] = hook_point
            self.mod_dict[name] = hook_point
            self.named_modules_dict[name] = module

        if allowed is not None:
            missing = allowed - set(self.hook_dict)
            if missing:
                raise ValueError(
                    f"hook_names not found as submodules of the model: {sorted(missing)}"
                )

    def run_with_cache(self, *args: Any, **kwargs: Any):  # type: ignore
        if "names_filter" in kwargs:
            # hacky way to make sure that the names_filter is passed to our forward method
            names_filter = kwargs["names_filter"]
            if isinstance(names_filter, str):
                names_filter = [names_filter]
            elif callable(names_filter):
                names_filter = [name for name in self.hook_dict if names_filter(name)]
            kwargs["_names_filter"] = names_filter
        return super().run_with_cache(*args, **kwargs)

    def forward(
        self,
        tokens: torch.Tensor,
        return_type: Literal["both", "logits"] = "logits",
        loss_per_token: bool = False,
        stop_at_layer: int | None = None,
        _names_filter: list[str] | None = None,
        **kwargs: Any,
    ) -> Output | torch.Tensor | None:
        # This is just what's needed for evals, not everything that HookedTransformer has
        if return_type not in (
            "both",
            "logits",
        ):
            raise NotImplementedError(
                "Only return_type supported is 'both' or 'logits' to match what's in evals.py and ActivationsStore"
            )

        stop_hooks = []
        if stop_at_layer is not None and _names_filter is not None:
            if return_type != "logits":
                raise NotImplementedError(
                    "stop_at_layer is not supported for return_type='both'"
                )
            stop_manager = StopManager(_names_filter)

            for hook_name in _names_filter:
                module = self.named_modules_dict[hook_name]
                stop_fn = stop_manager.get_stop_hook_fn(hook_name)
                stop_hooks.append(module.register_forward_hook(stop_fn))
        try:
            output = self.model(tokens)
            logits = _extract_logits_from_output(output)
        except StopForward:
            # If we stop early, we don't care about the return output
            return None  # type: ignore
        finally:
            for stop_hook in stop_hooks:
                stop_hook.remove()

        if return_type == "logits":
            return logits

        if logits is None:
            raise ValueError(
                "return_type='both' requires logits, but the model returned logits=None."
            )

        if tokens.device != logits.device:
            tokens = tokens.to(logits.device)
        loss = lm_cross_entropy_loss(logits, tokens, per_token=loss_per_token)
        return Output(logits, loss)

    def to_tokens(
        self,
        input: str | list[str],
        prepend_bos: bool | None = USE_DEFAULT_VALUE,
        padding_side: Literal["left", "right"] | None = USE_DEFAULT_VALUE,
        move_to_device: bool = True,
        truncate: bool = True,
    ) -> torch.Tensor:
        # Hackily modified version of HookedTransformer.to_tokens to work with ActivationsStore
        # Assumes that prepend_bos is always False, move_to_device is always False, and truncate is always False
        # copied from HookedTransformer.to_tokens

        if prepend_bos is not False:
            raise ValueError(
                "Only works with prepend_bos=False, to match ActivationsStore usage"
            )

        if padding_side is not None:
            raise ValueError(
                "Only works with padding_side=None, to match ActivationsStore usage"
            )

        if truncate is not False:
            raise ValueError(
                "Only works with truncate=False, to match ActivationsStore usage"
            )

        if move_to_device is not False:
            raise ValueError(
                "Only works with move_to_device=False, to match ActivationsStore usage"
            )

        tokens = self.tokenizer(
            input,
            return_tensors="pt",
            truncation=False,
            max_length=None,
        )["input_ids"]

        # We don't want to prepend bos but the tokenizer does it automatically, so we remove it manually
        if hasattr(self.tokenizer, "add_bos_token") and self.tokenizer.add_bos_token:  # type: ignore
            tokens = get_tokens_with_bos_removed(self.tokenizer, tokens)  # type: ignore
        return tokens  # type: ignore


def _extract_logits_from_output(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and isinstance(output[0], torch.Tensor):
        return output[0]
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    if hasattr(output, "logits"):
        return getattr(output, "logits")
    raise ValueError(
        f"Unsupported model output type for logits extraction: {type(output)}"
    )


def get_hook_fn(hook_point: HookPoint):
    def hook_fn(module: Any, input: Any, output: Any) -> Any:  # noqa: ARG001
        if isinstance(output, torch.Tensor):
            return hook_point(output)
        if isinstance(output, tuple) and isinstance(output[0], torch.Tensor):
            return (hook_point(output[0]), *output[1:])
        # if this isn't a tensor, just skip the hook entirely as this will break otherwise
        return output

    return hook_fn


class StopForward(Exception):
    pass


class StopManager:
    def __init__(self, hook_names: list[str]):
        self.hook_names = hook_names
        self.total_hook_names = len(set(hook_names))
        self.called_hook_names = set()

    def get_stop_hook_fn(self, hook_name: str) -> Callable[[Any, Any, Any], Any]:
        def stop_hook_fn(module: Any, input: Any, output: Any) -> Any:  # noqa: ARG001
            self.called_hook_names.add(hook_name)
            if len(self.called_hook_names) == self.total_hook_names:
                raise StopForward()
            return output

        return stop_hook_fn
