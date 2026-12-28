from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import torch
from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import (  # type: ignore[import-not-found]
    TransformerBridge,
)

from sae_lens import logger
from sae_lens.analysis.sae_wrapper import (
    _SAEWrapper,
    get_deep_attr,
    set_deep_attr,
    token_masks,
)
from sae_lens.load_model import boot_transformer_bridge
from sae_lens.saes.sae import SAE

SingleLoss = torch.Tensor  # Type alias for a single element tensor
LossPerToken = torch.Tensor
Loss = SingleLoss | LossPerToken


class SAETransformerBridge(TransformerBridge):  # type: ignore[misc,no-untyped-call]
    """A TransformerBridge subclass that supports attaching SAEs.

    This class provides the same SAE attachment functionality as HookedSAETransformer,
    but for TransformerLens's TransformerBridge instead of HookedTransformer, which
    TransformerLens 4.0 removed.

    TransformerBridge is a lightweight wrapper around HuggingFace models that provides
    hook points without the overhead of HookedTransformer's weight processing. This is
    useful for models not natively supported by HookedTransformer, such as Gemma 3.
    """

    _acts_to_saes: dict[str, _SAEWrapper]

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._acts_to_saes = {}
        # Track output hooks used by transcoders for cleanup
        self._transcoder_output_hooks: dict[str, str] = {}

    def forward(self, input: Any, *args: Any, **kwargs: Any) -> Any:
        # Inject token exclusion masks into wrappers before the forward pass
        with token_masks(
            self._acts_to_saes.values(), input, kwargs, self.to_tokens, self.tokenizer
        ):
            return super().forward(input, *args, **kwargs)

    @property
    def acts_to_saes(self) -> dict[str, SAE[Any]]:
        """Returns a dict mapping hook names to attached SAEs."""
        return {name: wrapper.sae for name, wrapper in self._acts_to_saes.items()}

    @classmethod
    def boot_transformers(  # type: ignore[override]
        cls,
        model_name: str,
        **kwargs: Any,
    ) -> "SAETransformerBridge":
        """Factory method to boot a model and return SAETransformerBridge instance.

        Args:
            model_name: The name of the model to load (e.g., "gpt2", "gemma-2-2b")
            **kwargs: Additional arguments passed to TransformerBridge.boot_transformers.
                HookedTransformer's weight processing kwargs (e.g. `fold_ln` and
                `center_writing_weights`, as in an SAE's
                `cfg.metadata.model_from_pretrained_kwargs`) are applied with
                TransformerBridge.process_weights instead.

        Returns:
            SAETransformerBridge instance with the loaded model
        """
        # Boot parent TransformerBridge
        bridge = boot_transformer_bridge(model_name, **kwargs)
        return cls._from_bridge(bridge)

    @classmethod
    def boot_native(cls, *args: Any, **kwargs: Any) -> "SAETransformerBridge":  # type: ignore[override]
        """Like `TransformerBridge.boot_native` (a randomly initialized model built from a config), but returns an
        SAETransformerBridge."""
        return cls._from_bridge(TransformerBridge.boot_native(*args, **kwargs))  # type: ignore[attr-defined]

    @classmethod
    def boot_tl_legacy(cls, *args: Any, **kwargs: Any) -> "SAETransformerBridge":  # type: ignore[override]
        """Like `TransformerBridge.boot_tl_legacy` (a model saved in the old HookedTransformer checkpoint format), but
        returns an SAETransformerBridge."""
        return cls._from_bridge(TransformerBridge.boot_tl_legacy(*args, **kwargs))  # type: ignore[attr-defined]

    @classmethod
    def _from_bridge(cls, bridge: TransformerBridge) -> "SAETransformerBridge":
        """Converts a booted TransformerBridge into an SAETransformerBridge."""
        # NOTE: this is super hacky and scary, but I don't know how else to achieve this given TLens' internal code
        bridge.__class__ = cls
        bridge._acts_to_saes = {}  # type: ignore[attr-defined]
        bridge._transcoder_output_hooks = {}  # type: ignore[attr-defined]
        return bridge  # type: ignore[return-value]

    def _resolve_hook_name(self, hook_name: str) -> str:
        """Resolve alias to actual hook name.

        TransformerBridge supports hook aliases like 'blocks.0.hook_mlp_out'
        that map to actual paths like 'blocks.0.mlp.hook_out', as well as
        priority-ordered fallback lists like ``hook_embed ->
        ['embed_ln.hook_out', 'embed.hook_out']``.
        """
        # Combine static and dynamic aliases
        aliases: dict[str, Any] = {
            **self.hook_aliases,
            **self._collect_hook_aliases_from_registry(),
        }
        resolved = aliases.get(hook_name, hook_name)
        if isinstance(resolved, list):
            # Like TransformerBridge, use the first hook in the list the model has
            return next(
                (name for name in resolved if name in self._hook_registry), hook_name
            )
        return resolved if isinstance(resolved, str) else hook_name

    def _sae_output_hook(self, name: str) -> str:
        """Return the resolved hook point that the SAE attached under name replaces."""
        return self._transcoder_output_hooks.get(name, self._resolve_hook_name(name))

    def _attached_name(self, hook_name: str) -> str:
        """Return the name of the SAE attached at the same hook as hook_name.

        An alias and its resolved name refer to the same hook, so an SAE attached
        under one is found under the other. Returns hook_name if none is attached.
        """
        if hook_name in self._acts_to_saes:
            return hook_name
        actual = self._resolve_hook_name(hook_name)
        return next(
            (
                name
                for name in self._acts_to_saes
                if self._resolve_hook_name(name) == actual
            ),
            hook_name,
        )

    def get_sae_hook_name(
        self, sae: SAE[Any], internal: str = "hook_sae_acts_post"
    ) -> str:
        """Get the full resolved hook name for an SAE's internal hook point.

        Since SAETransformerBridge resolves alias names (e.g.,
        ``blocks.0.hook_resid_pre``) to canonical names (e.g.,
        ``blocks.0.hook_in``) during :meth:`add_sae`, the actual hook
        registration path may differ from ``sae.cfg.metadata.hook_name``.
        For transcoders, the internal hooks are registered at the resolved
        output hook (``hook_name_out``) rather than the input hook.

        This method returns the resolved compound name as it appears in
        :attr:`hook_dict` and activation caches (e.g.,
        ``blocks.0.hook_in.hook_sae_acts_post``).

        Args:
            sae: The SAE whose hook name to resolve.
            internal: The SAE internal hook suffix
                (default: ``hook_sae_acts_post``).

        Returns:
            The fully-resolved compound hook name.
        """
        base = sae.cfg.metadata.hook_name_out or sae.cfg.metadata.hook_name
        resolved = self._resolve_hook_name(base)
        return f"{resolved}.{internal}"

    def add_sae(
        self,
        sae: SAE[Any],
        use_error_term: bool | None = None,
        exclude_special_tokens: bool | list[int] = False,
    ) -> None:
        """Attaches an SAE or Transcoder to the model.

        WARNING: This SAE will be permanently attached until you remove it with
        reset_saes. This function will also overwrite any existing SAE attached
        to the same hook point.

        Args:
            sae: The SAE or Transcoder to attach to the model.
            use_error_term: If True, computes error term so output matches what the
                model would have produced without the SAE. This works for both SAEs
                (where input==output hook) and transcoders (where they differ).
                Defaults to None (uses SAE's existing setting).
            exclude_special_tokens: If True, bypasses the SAE at special token
                positions (BOS, EOS, PAD, SEP, decoder-start) using the model
                tokenizer, so those positions keep their original activations.
                Pass a list of token IDs to specify custom exclusions.
                Defaults to False.
        """
        input_hook_alias = sae.cfg.metadata.hook_name
        output_hook_alias = sae.cfg.metadata.hook_name_out or input_hook_alias
        input_hook_actual = self._resolve_hook_name(input_hook_alias)
        output_hook_actual = self._resolve_hook_name(output_hook_alias)

        # Check if hooks exist
        if (input_hook_alias not in self._acts_to_saes) and (
            input_hook_actual not in self._hook_registry
        ):
            logger.warning(
                f"No hook found for {input_hook_alias}. Skipping. "
                f"Check model._hook_registry for available hooks."
            )
            return

        # Check if output hook exists (either as registry entry or already has SAE attached)
        output_hook_exists = (
            output_hook_actual in self._hook_registry
            or input_hook_alias in self._acts_to_saes
            or any(
                v == output_hook_actual for v in self._transcoder_output_hooks.values()
            )
        )
        if not output_hook_exists:
            logger.warning(f"No hook found for output {output_hook_alias}. Skipping.")
            return

        # Fully detach whatever is attached under this hook name before replacing it.
        # A transcoder sits at its output hook, so overwriting only its
        # _acts_to_saes entry would leave it spliced into the model.
        attached_name = self._attached_name(input_hook_alias)
        if attached_name in self._acts_to_saes:
            self._reset_sae(attached_name)
        # Only one SAE can sit at a hook point, so also detach an SAE or transcoder
        # whose output is at this SAE's output hook (e.g. an SAE on hook_mlp_out and
        # a transcoder writing to hook_mlp_out). Otherwise both stay listed as
        # attached while only the new one runs.
        for name in list(self._acts_to_saes):
            if self._sae_output_hook(name) == output_hook_actual:
                logger.warning(
                    f"Replacing the SAE attached at {name}, whose output is at "
                    f"{output_hook_alias}, with the new SAE."
                )
                self._reset_sae(name)

        bridge_disabled_hook_z_reshaping = False
        # Bridge hook aliases provide already-flattened (batch, pos, d_model) tensors,
        # unlike HookedTransformer's hook_z which provides (batch, pos, n_heads, d_head).
        # Disable hook_z reshaping so the SAE doesn't incorrectly merge pos and d_model.
        if getattr(sae, "hook_z_reshaping_mode", False):
            sae.turn_off_forward_pass_hook_z_reshaping()
            bridge_disabled_hook_z_reshaping = True

        # Always use wrapper - it handles both SAEs and transcoders uniformly
        # If use_error_term not specified, respect SAE's existing setting
        effective_use_error_term = (
            use_error_term if use_error_term is not None else sae.use_error_term
        )
        wrapper = _SAEWrapper(
            sae,
            use_error_term=effective_use_error_term,
            exclude_special_tokens=exclude_special_tokens,
        )
        wrapper.bridge_disabled_hook_z_reshaping = bridge_disabled_hook_z_reshaping  # type: ignore[reportArgumentType]

        # For transcoders (input != output), capture input at input hook
        if input_hook_alias != output_hook_alias:
            input_hook_point = get_deep_attr(self, input_hook_actual)
            if isinstance(input_hook_point, HookPoint):
                wrapper.attach_input_capture(input_hook_point)
            self._transcoder_output_hooks[input_hook_alias] = output_hook_actual

        # Store wrapper in _acts_to_saes and at output hook. The replaced HookPoint
        # stays in _hook_registry since TransformerBridge expects registry values to
        # be HookPoints and resolves hook aliases from the registry. hook_dict hides it.
        set_deep_attr(self, output_hook_actual, wrapper)
        self._acts_to_saes[input_hook_alias] = wrapper

        # Register wrapper's internal hooks in the registry so they appear in cache
        # and can be targeted by fwd_hooks. Like the bridge's own hook aliases, the
        # same HookPoint is also registered under the alias path (e.g.
        # blocks.0.hook_resid_post.hook_sae_acts_post), as HookedSAETransformer users write.
        for hook_name, hook in wrapper.named_modules():
            if isinstance(hook, HookPoint) and hook_name:
                full_name = f"{output_hook_actual}.{hook_name}"
                hook.name = full_name
                self._hook_registry[full_name] = hook
                self._hook_registry[f"{output_hook_alias}.{hook_name}"] = hook

    def _reset_sae(
        self, act_name: str, prev_wrapper: _SAEWrapper | None = None
    ) -> None:
        """Resets an SAE that was attached to the model.

        By default will remove the SAE from that hook_point.
        If prev_wrapper is provided, will restore that wrapper's SAE with its settings.

        Args:
            act_name: The hook_name of the SAE to reset
            prev_wrapper: The previous wrapper to restore. If None, will just
                remove the SAE from this hook point. Defaults to None.
        """
        if act_name not in self._acts_to_saes:
            if prev_wrapper is not None:
                # The SAE was already detached, e.g. replaced by an SAE sharing its
                # output hook, so there is nothing to remove before restoring it
                self._restore_wrapper(prev_wrapper)
                return
            logger.warning(
                f"No SAE is attached to {act_name}. There's nothing to reset."
            )
            return

        actual_name = self._resolve_hook_name(act_name)

        # Determine output hook location (different from input for transcoders)
        output_hook = self._transcoder_output_hooks.pop(act_name, actual_name)

        # Get wrapper before resetting to clean up its hooks
        wrapper = self._acts_to_saes[act_name]

        # For transcoders, remove the input capture hook. Other permanent hooks on
        # the input hook point (e.g. ones added with add_perma_hook) are kept.
        if output_hook != actual_name:
            input_hook_point = get_deep_attr(self, actual_name)
            if isinstance(input_hook_point, HookPoint):
                wrapper.detach_input_capture(input_hook_point)

        # Remove wrapper's internal hooks from registry, under both names
        output_alias = wrapper.sae.cfg.metadata.hook_name_out or act_name
        for hook_name, hook in wrapper.named_modules():
            if isinstance(hook, HookPoint) and hook_name:
                self._hook_registry.pop(f"{output_hook}.{hook_name}", None)
                self._hook_registry.pop(f"{output_alias}.{hook_name}", None)

        # Restore hook_z reshaping if it was disabled for Bridge compatibility
        sae = wrapper.sae
        if (
            getattr(wrapper, "bridge_disabled_hook_z_reshaping", False)
            and sae.cfg.reshape_activations == "hook_z"
            and not getattr(sae, "hook_z_reshaping_mode", True)
        ):
            sae.turn_on_forward_pass_hook_z_reshaping()

        # Put back the HookPoint the SAE replaced. add_sae leaves it in _hook_registry,
        # and aliases (e.g. hook_embed, or blocks.0.hook_mlp_out in compatibility mode)
        # still point at it, so a new HookPoint would leave them out of the forward pass.
        hook_point = self._hook_registry.get(output_hook)
        if not isinstance(hook_point, HookPoint):
            hook_point = HookPoint()
        hook_point_name = hook_point.name or output_hook
        # Setting the attribute renames the HookPoint to the bare attribute name (e.g.
        # "hook_out"), and the bridge then fails to find it by its full name.
        set_deep_attr(self, output_hook, hook_point)
        hook_point.name = hook_point_name
        self._hook_registry[output_hook] = hook_point

        del self._acts_to_saes[act_name]
        # Attaching the SAE renamed its hook points to their paths in this model
        sae.setup()

        if prev_wrapper is not None:
            self._restore_wrapper(prev_wrapper)

    def _restore_wrapper(self, prev_wrapper: _SAEWrapper) -> None:
        """Attach the SAE held by prev_wrapper again, with the same settings."""
        self.add_sae(
            prev_wrapper.sae,
            use_error_term=prev_wrapper.use_error_term,
            exclude_special_tokens=prev_wrapper.exclude_special_tokens,
        )

    def reset_saes(
        self,
        act_names: str | list[str] | None = None,
    ) -> None:
        """Reset the SAEs attached to the model.

        If act_names are provided will just reset SAEs attached to those hooks.
        Otherwise will reset all SAEs attached to the model.

        Args:
            act_names: The act_names of the SAEs to reset. If None, will reset all
                SAEs attached to the model. Defaults to None.
        """
        if isinstance(act_names, str):
            act_names = [act_names]
        elif act_names is None:
            act_names = list(self._acts_to_saes.keys())

        for act_name in act_names:
            self._reset_sae(act_name)

    def run_with_saes(
        self,
        *model_args: Any,
        saes: SAE[Any] | list[SAE[Any]] = [],
        reset_saes_end: bool = True,
        use_error_term: bool | None = None,
        exclude_special_tokens: bool | list[int] = False,
        **model_kwargs: Any,
    ) -> torch.Tensor | Loss | tuple[torch.Tensor, Loss] | None:
        """Wrapper around forward pass.

        Runs the model with the given SAEs attached for one forward pass, then
        removes them. By default, will reset all SAEs to original state after.

        Args:
            *model_args: Positional arguments for the model forward pass
            saes: The SAEs to be attached for this forward pass
            reset_saes_end: If True, all SAEs added during this run are removed
                at the end, and previously attached SAEs are restored to their
                original state. Default is True.
            use_error_term: If provided, will set the use_error_term attribute
                of all SAEs attached during this run to this value. Defaults to None.
            exclude_special_tokens: If True, bypasses the SAE at special token
                positions (BOS, EOS, PAD, SEP, decoder-start) using the model
                tokenizer, so those positions keep their original activations.
                Pass a list of token IDs to specify custom exclusions.
                Defaults to False.
            **model_kwargs: Keyword arguments for the model forward pass
        """
        with self.saes(
            saes=saes,
            reset_saes_end=reset_saes_end,
            use_error_term=use_error_term,
            exclude_special_tokens=exclude_special_tokens,
        ):
            return self(*model_args, **model_kwargs)

    def run_with_cache_with_saes(
        self,
        *model_args: Any,
        saes: SAE[Any] | list[SAE[Any]] = [],
        reset_saes_end: bool = True,
        use_error_term: bool | None = None,
        exclude_special_tokens: bool | list[int] = False,
        return_cache_object: bool = True,
        remove_batch_dim: bool = False,
        **kwargs: Any,
    ) -> tuple[
        torch.Tensor | Loss | tuple[torch.Tensor, Loss] | None,
        ActivationCache | dict[str, torch.Tensor],
    ]:
        """Wrapper around 'run_with_cache'.

        Attaches given SAEs before running the model with cache and then removes them.
        By default, will reset all SAEs to original state after.

        Args:
            *model_args: Positional arguments for the model forward pass
            saes: The SAEs to be attached for this forward pass
            reset_saes_end: If True, all SAEs added during this run are removed
                at the end, and previously attached SAEs are restored to their
                original state. Default is True.
            use_error_term: If provided, will set the use_error_term attribute
                of all SAEs attached during this run to this value. Defaults to None.
            exclude_special_tokens: If True, bypasses the SAE at special token
                positions (BOS, EOS, PAD, SEP, decoder-start) using the model
                tokenizer, so those positions keep their original activations.
                Pass a list of token IDs to specify custom exclusions.
                Defaults to False.
            return_cache_object: If True, returns an ActivationCache object with
                useful methods, otherwise returns a dictionary of activations.
            remove_batch_dim: Whether to remove the batch dimension
                (only works for batch_size==1). Defaults to False.
            **kwargs: Keyword arguments for the model forward pass
        """
        with self.saes(
            saes=saes,
            reset_saes_end=reset_saes_end,
            use_error_term=use_error_term,
            exclude_special_tokens=exclude_special_tokens,
        ):
            return self.run_with_cache(
                *model_args,
                return_cache_object=return_cache_object,  # type: ignore[arg-type]
                remove_batch_dim=remove_batch_dim,
                **kwargs,
            )  # type: ignore[return-value]

    def run_with_hooks_with_saes(
        self,
        *model_args: Any,
        saes: SAE[Any] | list[SAE[Any]] = [],
        reset_saes_end: bool = True,
        use_error_term: bool | None = None,
        exclude_special_tokens: bool | list[int] = False,
        fwd_hooks: list[tuple[str | Callable[..., Any], Callable[..., Any]]] = [],
        bwd_hooks: list[tuple[str | Callable[..., Any], Callable[..., Any]]] = [],
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
        **model_kwargs: Any,
    ) -> Any:
        """Wrapper around 'run_with_hooks'.

        Attaches the given SAEs to the model before running the model with hooks
        and then removes them. By default, will reset all SAEs to original state after.

        Args:
            *model_args: Positional arguments for the model forward pass
            saes: The SAEs to be attached for this forward pass
            reset_saes_end: If True, all SAEs added during this run are removed
                at the end, and previously attached SAEs are restored to their
                original state. Default is True.
            use_error_term: If provided, will set the use_error_term attribute
                of all SAEs attached during this run to this value. Defaults to None.
            exclude_special_tokens: If True, bypasses the SAE at special token
                positions (BOS, EOS, PAD, SEP, decoder-start) using the model
                tokenizer, so those positions keep their original activations.
                Pass a list of token IDs to specify custom exclusions.
                Defaults to False.
            fwd_hooks: List of forward hooks to apply
            bwd_hooks: List of backward hooks to apply
            reset_hooks_end: Whether to reset the hooks at the end of the forward
                pass. Default is True.
            clear_contexts: Whether to clear the contexts at the end of the forward
                pass. Default is False.
            **model_kwargs: Keyword arguments for the model forward pass
        """
        with self.saes(
            saes=saes,
            reset_saes_end=reset_saes_end,
            use_error_term=use_error_term,
            exclude_special_tokens=exclude_special_tokens,
        ):
            return self.run_with_hooks(
                *model_args,
                fwd_hooks=fwd_hooks,
                bwd_hooks=bwd_hooks,
                reset_hooks_end=reset_hooks_end,
                clear_contexts=clear_contexts,
                **model_kwargs,
            )

    @contextmanager
    def saes(
        self,
        saes: SAE[Any] | list[SAE[Any]] = [],
        reset_saes_end: bool = True,
        use_error_term: bool | None = None,
        exclude_special_tokens: bool | list[int] = False,
    ):  # type: ignore[no-untyped-def]
        """A context manager for adding temporary SAEs to the model.

        By default will keep track of previously attached SAEs, and restore them
        when the context manager exits.

        Args:
            saes: SAEs to be attached.
            reset_saes_end: If True, removes all SAEs added by this context manager
                when the context manager exits, returning previously attached SAEs
                to their original state.
            use_error_term: If provided, will set the use_error_term attribute of
                all SAEs attached during this run to this value. Defaults to None.
            exclude_special_tokens: If True, bypasses the SAE at special token
                positions (BOS, EOS, PAD, SEP, decoder-start) using the model
                tokenizer, so those positions keep their original activations.
                Pass a list of token IDs to specify custom exclusions.
                Defaults to False.
        """
        saes_to_restore: list[tuple[str, _SAEWrapper | None]] = []
        if isinstance(saes, SAE):
            saes = [saes]
        try:
            for sae in saes:
                act_name = sae.cfg.metadata.hook_name
                attached_name = self._attached_name(act_name)
                # An SAE whose output is at this SAE's output hook is replaced too.
                # Record it first, so it is put back after this SAE is removed.
                output_hook = self._resolve_hook_name(
                    sae.cfg.metadata.hook_name_out or act_name
                )
                for name, wrapper in list(self._acts_to_saes.items()):
                    if (
                        name != attached_name
                        and self._sae_output_hook(name) == output_hook
                    ):
                        saes_to_restore.append((name, wrapper))
                prev_wrapper = self._acts_to_saes.get(attached_name)
                saes_to_restore.append((act_name, prev_wrapper))
                self.add_sae(
                    sae,
                    use_error_term=use_error_term,
                    exclude_special_tokens=exclude_special_tokens,
                )
            yield self
        finally:
            if reset_saes_end:
                # Undo in reverse order: when two of these SAEs share a hook, the later
                # one recorded the earlier one as the SAE to put back
                for act_name, prev_wrapper in reversed(saes_to_restore):
                    self._reset_sae(act_name, prev_wrapper)

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        """Return the hook registry, excluding hook points replaced by attached SAEs.

        The internal hooks of attached SAEs (like hook_sae_acts_post, hook_sae_input,
        etc.) are registered by :meth:`add_sae` with their full path names.
        """
        replaced_hooks = {self._sae_output_hook(name) for name in self._acts_to_saes}
        return {
            name: hook
            for name, hook in self._hook_registry.items()
            if name not in replaced_hooks
        }
