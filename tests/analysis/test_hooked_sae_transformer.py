# type: ignore

import pytest
import torch
from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.hook_points import HookPoint  # Hooking utilities

from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.saes.sae import SAE, SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from sae_lens.saes.transcoder import (
    SkipTranscoder,
    SkipTranscoderConfig,
    Transcoder,
    TranscoderConfig,
)
from tests.helpers import (
    TINYSTORIES_MODEL,
    assert_close,
    assert_not_close,
    random_params,
)

if not has_hooked_transformer():
    pytest.skip(
        "HookedTransformer was removed in transformer-lens 4.0", allow_module_level=True
    )

from transformer_lens import HookedTransformer, HookedTransformerConfig
from transformer_lens.HookedTransformer import Loss

from sae_lens.analysis.hooked_sae_transformer import (
    HookedSAETransformer,
    _SAEWrapper,
    get_deep_attr,
)

MODEL = TINYSTORIES_MODEL
prompt = "Hello World!"


Output = torch.Tensor | tuple[torch.Tensor, Loss] | None


def get_logits(output: Output) -> torch.Tensor:
    if output is None:
        raise ValueError("Model output is None")
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and len(output) == 2:
        return output[0]
    raise ValueError(f"Unexpected output type: {type(output)}")


class Counter:
    def __init__(self):
        self.count = 0

    def inc(self, *args, **kwargs):  # type: ignore
        self.count += 1


@pytest.fixture(scope="module")
def model():
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")
    yield model
    model.reset_saes()  # type: ignore


@pytest.fixture(scope="module")
def original_logits(model: HookedTransformer):
    return model(prompt)


def get_hooked_sae(model: HookedTransformer, act_name: str) -> SAE:
    site_to_size = {
        "hook_z": model.cfg.d_head * model.cfg.n_heads,
        "hook_mlp_out": model.cfg.d_model,
        "hook_resid_pre": model.cfg.d_model,
        "hook_post": model.cfg.d_mlp,
        "hook_in": model.cfg.d_model,
    }
    site = act_name.split(".")[-1]
    d_in = site_to_size[site]

    sae_cfg = StandardSAEConfig(
        d_in=d_in,
        d_sae=d_in * 2,
        dtype="float32",
        device="cpu",
        reshape_activations="hook_z" if act_name.endswith("hook_z") else "none",
        metadata=SAEMetadata(
            model_name=MODEL,
            hook_name=act_name,
            hook_head_index=None,
            prepend_bos=True,
        ),
    )
    return StandardSAE(sae_cfg)


@pytest.fixture(
    scope="module",
    params=[
        "blocks.0.attn.hook_z",
        "blocks.0.hook_mlp_out",
        "blocks.0.mlp.hook_post",
        "blocks.0.hook_resid_pre",
    ],
    ids=[
        "blocks.0.attn.hook_z",
        "blocks.0.hook_mlp_out",
        "blocks.0.mlp.hook_post",
        "blocks.0.hook_resid_pre",
    ],
)
def hooked_sae(
    model: HookedTransformer,
    request: pytest.FixtureRequest,
) -> SAE:
    return get_hooked_sae(model, request.param)


@pytest.fixture(scope="module")
def list_of_hooked_saes(
    model: HookedTransformer,
):
    act_names = [
        "blocks.0.attn.hook_z",
        "blocks.0.hook_mlp_out",
        "blocks.0.mlp.hook_post",
        "blocks.0.hook_resid_pre",
    ]

    return [get_hooked_sae(model, act_name) for act_name in act_names]


def test_model_with_no_saes_matches_original_model(
    model: HookedTransformer, original_logits: torch.Tensor
):
    """Verifies that HookedSAETransformer behaves like a normal HookedTransformer model when no SAEs are attached."""
    assert len(model._acts_to_saes) == 0  # type: ignore
    logits = model(prompt)
    assert_close(original_logits, logits)


def test_model_with_saes_does_not_match_original_model(
    model: HookedTransformer,
    hooked_sae: SAE,
    original_logits: torch.Tensor,
):
    """Verifies that the attached (and turned on) SAEs actually affect the models output logits"""
    assert len(model._acts_to_saes) == 0  # type: ignore
    model.add_sae(hooked_sae)  # type: ignore
    assert len(model._acts_to_saes) == 1  # type: ignore
    logits_with_saes = model(prompt)
    assert_not_close(original_logits, logits_with_saes)
    model.reset_saes()


def test_add_sae(model: HookedTransformer, hooked_sae: SAE):
    """Verifies that add_sae correctly updates the model's _acts_to_saes dictionary and replaces the HookPoint."""
    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae)  # type: ignore
    assert len(model._acts_to_saes) == 1  # type: ignore
    assert model._acts_to_saes[act_name].sae == hooked_sae
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == hooked_sae
    model.reset_saes()


def test_acts_to_saes_property_returns_unwrapped_saes(
    model: HookedSAETransformer, hooked_sae: SAE
):
    """Verifies that acts_to_saes property returns unwrapped SAEs, not wrappers."""
    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae)

    # The property should return the underlying SAE, not the wrapper
    assert act_name in model.acts_to_saes
    assert model.acts_to_saes[act_name] == hooked_sae
    assert not isinstance(model.acts_to_saes[act_name], _SAEWrapper)

    # The internal dict should have wrappers
    assert isinstance(model._acts_to_saes[act_name], _SAEWrapper)

    model.reset_saes()


def test_add_sae_warns_for_invalid_hook(
    model: HookedSAETransformer, caplog: pytest.LogCaptureFixture
):
    """Verifies that add_sae logs a warning when given an invalid hook name."""
    cfg = StandardSAEConfig(
        d_in=model.cfg.d_model,
        d_sae=model.cfg.d_model * 2,
        metadata=SAEMetadata(hook_name="invalid.hook.name"),
    )
    sae = StandardSAE(cfg)

    with caplog.at_level("WARNING"):
        model.add_sae(sae)

    assert "No hook found for invalid.hook.name" in caplog.text
    assert len(model._acts_to_saes) == 0


def test_reset_sae_warns_for_unattached_sae(
    model: HookedSAETransformer, caplog: pytest.LogCaptureFixture
):
    """Verifies that reset_sae logs a warning when no SAE is attached."""
    with caplog.at_level("WARNING"):
        model._reset_sae("blocks.0.hook_mlp_out")

    assert "No SAE is attached to blocks.0.hook_mlp_out" in caplog.text


def test_add_sae_overwrites_prev_sae(model: HookedTransformer, hooked_sae: SAE):
    """Verifies that add_sae correctly updates the model's _acts_to_saes dictionary and replaces the HookPoint."""

    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae)

    assert len(model._acts_to_saes) == 1
    assert model._acts_to_saes[act_name].sae == hooked_sae
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == hooked_sae

    second_hooked_sae = SAE.from_dict(hooked_sae.cfg.to_dict())  # type: ignore
    model.add_sae(second_hooked_sae)
    assert len(model._acts_to_saes) == 1
    assert model._acts_to_saes[act_name].sae == second_hooked_sae
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == second_hooked_sae
    model.reset_saes()


def test_reset_sae_removes_sae_by_default(model: HookedTransformer, hooked_sae: SAE):
    """Verifies that reset_sae correctly removes the SAE from the model's _acts_to_saes dictionary and replaces the wrapper with a HookPoint."""

    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae)
    assert len(model._acts_to_saes) == 1
    assert model._acts_to_saes[act_name].sae == hooked_sae
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == hooked_sae
    model._reset_sae(act_name)
    assert len(model._acts_to_saes) == 0
    assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_reset_sae_replaces_sae(model: HookedTransformer, hooked_sae: SAE):
    """Verifies that reset_sae correctly removes the SAE from the model's _acts_to_saes dictionary and replaces the wrapper with a new wrapper."""

    act_name = hooked_sae.cfg.metadata.hook_name
    second_hooked_sae = SAE.from_dict(hooked_sae.cfg.to_dict())  # type: ignore

    model.add_sae(hooked_sae)
    assert len(model._acts_to_saes) == 1
    assert model._acts_to_saes[act_name].sae == hooked_sae
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == hooked_sae
    model._reset_sae(act_name, _SAEWrapper(second_hooked_sae))
    assert len(model._acts_to_saes) == 1
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.sae == second_hooked_sae
    model.reset_saes()


@pytest.mark.parametrize("detach", ["reset_saes", "replaced_by_add_sae"])
def test_detached_sae_gets_its_own_hook_names_back(
    model: HookedSAETransformer, detach: str
):
    sae = get_hooked_sae(model, "blocks.0.hook_mlp_out")
    model.add_sae(sae)
    if detach == "replaced_by_add_sae":
        model.add_sae(get_hooked_sae(model, "blocks.0.hook_mlp_out"))
    model.reset_saes()

    assert {hook.name for hook in sae.hook_dict.values()} == set(sae.hook_dict)
    _, cache = sae.run_with_cache(torch.randn(1, 2, sae.cfg.d_in))
    assert "hook_sae_acts_post" in cache


def test_reset_saes_removes_all_saes_by_default(
    model: HookedTransformer, list_of_hooked_saes: list[SAE]
):
    """Verifies that reset_saes correctly removes all SAEs from the model's _acts_to_saes dictionary and replaces the HookedSAEs with HookPoints."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    for hooked_sae in list_of_hooked_saes:
        model.add_sae(hooked_sae)
    assert len(model._acts_to_saes) == len(act_names)
    for act_name, hooked_sae in zip(act_names, list_of_hooked_saes):
        assert model._acts_to_saes[act_name].sae == hooked_sae
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.sae == hooked_sae
    model.reset_saes()
    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_reset_saes_with_specific_act_names(
    model: HookedTransformer, list_of_hooked_saes: list[SAE]
):
    """Verifies that reset_saes can reset specific SAEs by act_name."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]

    for hooked_sae in list_of_hooked_saes:
        model.add_sae(hooked_sae)

    assert len(model._acts_to_saes) == len(act_names)

    # Reset only the first SAE
    model.reset_saes(act_names[0])
    assert len(model._acts_to_saes) == len(act_names) - 1
    assert act_names[0] not in model._acts_to_saes
    assert isinstance(get_deep_attr(model, act_names[0]), HookPoint)

    # Remaining SAEs should still be attached
    for act_name in act_names[1:]:
        assert act_name in model._acts_to_saes

    model.reset_saes()


def test_saes_context_manager_removes_saes_after(
    model: HookedTransformer, list_of_hooked_saes: list[SAE]
):
    """Verifies that the model.saes context manager successfully adds the SAEs for the specified activation name in the context manager and resets off after the context manager exits."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]

    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    with model.saes(saes=list_of_hooked_saes):
        for act_name, hooked_sae in zip(act_names, list_of_hooked_saes):
            assert model._acts_to_saes[act_name].sae == hooked_sae
            wrapper = get_deep_attr(model, act_name)
            assert isinstance(wrapper, _SAEWrapper)
            assert wrapper.sae == hooked_sae
        model.forward(prompt)  # type: ignore
    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_saes_context_manager_restores_previous_sae_state(
    model: HookedTransformer, list_of_hooked_saes: list[SAE]
):
    """Verifies that the model.saes context manager successfully adds the SAEs for the specified activation name in the context manager and resets off after the context manager exits."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]

    # First add SAEs statefully
    prev_hooked_saes = list_of_hooked_saes
    for act_name, prev_hooked_sae in zip(act_names, prev_hooked_saes):
        model.add_sae(prev_hooked_sae)
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.sae == prev_hooked_sae
    assert len(model._acts_to_saes) == len(prev_hooked_saes)

    # Now temporarily run with new SAEs
    hooked_saes = [get_hooked_sae(model, act_name) for act_name in act_names]
    with model.saes(saes=hooked_saes):
        for act_name, hooked_sae in zip(act_names, hooked_saes):
            assert model._acts_to_saes[act_name].sae == hooked_sae
            wrapper = get_deep_attr(model, act_name)
            assert isinstance(wrapper, _SAEWrapper)
            assert wrapper.sae == hooked_sae
        model.forward(prompt)  # type: ignore

    # Check that the previously attached SAEs have been restored
    assert len(model._acts_to_saes) == len(prev_hooked_saes)
    for act_name, prev_hooked_sae in zip(act_names, prev_hooked_saes):
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.sae == prev_hooked_sae
    model.reset_saes()


def test_saes_context_manager_run_with_cache(
    model: HookedTransformer, list_of_hooked_saes: list[SAE]
):
    """Verifies that the model.run_with_cache method works correctly in the context manager."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    with model.saes(saes=list_of_hooked_saes):
        for act_name, hooked_sae in zip(act_names, list_of_hooked_saes):
            assert model._acts_to_saes[act_name].sae == hooked_sae
            wrapper = get_deep_attr(model, act_name)
            assert isinstance(wrapper, _SAEWrapper)
            assert wrapper.sae == hooked_sae
        model.run_with_cache(prompt)
    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_run_with_saes(
    model: HookedTransformer,
    list_of_hooked_saes: list[SAE],
    original_logits: torch.Tensor,
):
    """Verifies that the model.run_with_saes method works correctly. The logits with SAEs should be different from the original logits, but the SAE should be removed immediately after the forward pass."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    assert len(model._acts_to_saes) == 0
    logits_with_saes = model.run_with_saes(prompt, saes=list_of_hooked_saes)
    assert_not_close(logits_with_saes, original_logits)
    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_run_with_cache(
    model: HookedTransformer,
    list_of_hooked_saes: list[SAE],
    original_logits: torch.Tensor,
):
    """Verifies that the model.run_with_cache method works correctly. The logits with SAEs should be different from the original logits and the cache should contain SAE activations for the attached SAE."""
    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    for hooked_sae in list_of_hooked_saes:
        model.add_sae(hooked_sae)
    assert len(model._acts_to_saes) == len(list_of_hooked_saes)
    logits_with_saes, cache = model.run_with_cache(prompt)
    assert_not_close(logits_with_saes, original_logits)
    assert isinstance(cache, ActivationCache)
    for act_name, hooked_sae in zip(act_names, list_of_hooked_saes):
        assert act_name + ".hook_sae_acts_post" in cache
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.sae == hooked_sae
    model.reset_saes()


def test_run_with_cache_with_saes(
    model: HookedTransformer,
    list_of_hooked_saes: list[SAE],
    original_logits: torch.Tensor,
):
    """Verifies that the model.run_with_cache_with_saes method works correctly. The logits with SAEs should be different from the original logits and the cache should contain SAE activations for the attached SAE."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    logits_with_saes, cache = model.run_with_cache_with_saes(
        prompt, saes=list_of_hooked_saes
    )
    assert_not_close(logits_with_saes, original_logits)
    assert isinstance(cache, ActivationCache)

    assert len(model._acts_to_saes) == 0
    for act_name, _ in zip(act_names, list_of_hooked_saes):
        assert act_name + ".hook_sae_acts_post" in cache
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()


def test_run_with_hooks(
    model: HookedTransformer,
    list_of_hooked_saes: list[SAE],
    original_logits: torch.Tensor,
):
    """Verifies that the model.run_with_hooks method works correctly when SAEs are attached. The count should be incremented by 1 when the hooked SAE is called, and the SAE should stay attached after the forward pass"""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]
    c = Counter()

    for hooked_sae in list_of_hooked_saes:
        model.add_sae(hooked_sae)

    logits_with_saes = model.run_with_hooks(
        prompt,
        fwd_hooks=[(act_name + ".hook_sae_acts_post", c.inc) for act_name in act_names],
    )
    assert_not_close(logits_with_saes, original_logits)

    for act_name, hooked_sae in zip(act_names, list_of_hooked_saes):
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.sae == hooked_sae
    assert c.count == len(act_names)
    model.reset_saes()
    model.remove_all_hook_fns(including_permanent=True)


def test_run_with_hooks_with_saes(
    model: HookedTransformer,
    list_of_hooked_saes: list[SAE],
    original_logits: torch.Tensor,
):
    """Verifies that the model.run_with_hooks_with_saes method works correctly when SAEs are attached. The count should be incremented by 1 when the hooked SAE is called, but the SAE should be removed immediately after the forward pass."""

    act_names = [
        hooked_sae.cfg.metadata.hook_name for hooked_sae in list_of_hooked_saes
    ]

    c = Counter()

    logits_with_saes = model.run_with_hooks_with_saes(
        prompt,
        saes=list_of_hooked_saes,
        fwd_hooks=[(act_name + ".hook_sae_acts_post", c.inc) for act_name in act_names],
    )
    assert_not_close(logits_with_saes, original_logits)
    assert c.count == len(act_names)

    assert len(model._acts_to_saes) == 0
    for act_name in act_names:
        assert isinstance(get_deep_attr(model, act_name), HookPoint)
    model.reset_saes()
    model.remove_all_hook_fns(including_permanent=True)


def test_run_with_hooks_with_saes_use_error_term_restores_clean_output(
    model: HookedSAETransformer,
    original_logits: torch.Tensor,
):
    sae = get_hooked_sae(model, "blocks.0.hook_resid_pre")
    random_params(sae)

    with_error_term = model.run_with_hooks_with_saes(
        prompt, saes=[sae], use_error_term=True, fwd_hooks=[]
    )
    without_error_term = model.run_with_hooks_with_saes(
        prompt, saes=[sae], fwd_hooks=[]
    )

    assert_close(with_error_term, original_logits, atol=1e-4)
    assert_not_close(without_error_term, original_logits)


def test_steering_sae_latents_with_error_term_matches_adding_decoder_directions(
    model: HookedSAETransformer,
    original_logits: torch.Tensor,
):
    sae = get_hooked_sae(model, "blocks.0.hook_resid_pre")
    random_params(sae)
    hook_name = sae.cfg.metadata.hook_name
    features = torch.tensor([1, 5, 7])
    strengths = torch.tensor([2.0, -1.0, 0.5])

    steering_vector = strengths @ sae.W_dec[features]

    def add_steering_vector(acts: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        return acts + steering_vector

    def steer_latents(sae_acts: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        sae_acts[:, :, features] += strengths
        return sae_acts

    logits_from_vector = model.run_with_hooks(
        prompt, fwd_hooks=[(hook_name, add_steering_vector)]
    )

    with model.saes(saes=[sae], use_error_term=True):
        logits_from_latents = model.run_with_hooks(
            prompt,
            fwd_hooks=[(f"{hook_name}.hook_sae_acts_post", steer_latents)],
        )

    assert_not_close(logits_from_vector, original_logits)
    assert_close(logits_from_latents, logits_from_vector, atol=1e-4)


def test_model_with_use_error_term_saes_matches_original_model(
    model: HookedTransformer,
    hooked_sae: SAE,
    original_logits: torch.Tensor,
):
    """Verifies that the attached (and turned on) SAEs actually affect the models output logits"""
    assert len(model._acts_to_saes) == 0
    model.add_sae(hooked_sae, use_error_term=True)
    assert len(model._acts_to_saes) == 1
    logits_with_saes = model(prompt)
    model.reset_saes()
    assert_close(original_logits, logits_with_saes, atol=1e-4)


def test_add_sae_with_use_error_term(model: HookedSAETransformer, hooked_sae: SAE):
    """Verifies that add_sae correctly sets the use_error_term on the wrapper."""
    act_name = hooked_sae.cfg.metadata.hook_name

    model.add_sae(hooked_sae, use_error_term=True)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is True

    model.add_sae(hooked_sae, use_error_term=False)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False

    # None defaults to SAE's setting (currently False)
    model.add_sae(hooked_sae, use_error_term=None)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False  # SAE's use_error_term is False

    model.reset_saes()


def test_add_sae_respects_sae_use_error_term_setting(
    model: HookedSAETransformer, hooked_sae: SAE
):
    """Verifies that add_sae respects the SAE's use_error_term when None is passed."""
    act_name = hooked_sae.cfg.metadata.hook_name

    # When SAE has use_error_term=True and we pass None, should use SAE's setting
    hooked_sae._use_error_term = True  # Set directly to avoid deprecation warning
    model.add_sae(hooked_sae, use_error_term=None)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is True  # Respects SAE's setting

    model.reset_saes()

    # Explicit False should override SAE's True
    model.add_sae(hooked_sae, use_error_term=False)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.use_error_term is False

    model.reset_saes()
    hooked_sae._use_error_term = False  # Reset to original


def test_error_term_is_not_double_counted_when_sae_has_use_error_term_set(
    model: HookedSAETransformer,
):
    act_name = "blocks.0.hook_resid_pre"
    sae = get_hooked_sae(model, act_name)
    random_params(sae)
    sae._use_error_term = True  # legacy setting, set directly to avoid warning
    _, clean_cache = model.run_with_cache(prompt)
    clean_act = clean_cache[act_name]

    _, cache = model.run_with_cache_with_saes(prompt, saes=[sae])

    assert_close(
        cache[act_name + ".hook_sae_error"],
        clean_act - sae.decode(sae.encode(clean_act)),
    )
    assert_close(cache[act_name + ".hook_sae_output"], clean_act)
    assert sae._use_error_term is True


def test_saes_context_manager_with_use_error_term(
    model: HookedSAETransformer, hooked_sae: SAE
):
    """Verifies that the saes context manager correctly handles use_error_term."""
    act_name = hooked_sae.cfg.metadata.hook_name
    original_use_error_term = hooked_sae.use_error_term

    with model.saes(saes=[hooked_sae], use_error_term=True):
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.use_error_term is True

    assert hooked_sae.use_error_term == original_use_error_term
    assert len(model._acts_to_saes) == 0


def test_run_with_saes_with_use_error_term(
    model: HookedSAETransformer,
    hooked_sae: SAE,
    recwarn: pytest.WarningsRecorder,
):
    """Verifies that run_with_saes correctly handles use_error_term."""
    original_use_error_term = hooked_sae.use_error_term

    model.run_with_saes(prompt, saes=[hooked_sae], use_error_term=True)
    assert hooked_sae.use_error_term == original_use_error_term
    assert len(model._acts_to_saes) == 0

    # Also test with SAE that already has use_error_term=True (legacy usage)
    hooked_sae._use_error_term = True  # Set directly to avoid warning during setup
    model.run_with_saes(prompt, saes=[hooked_sae])
    hooked_sae._use_error_term = original_use_error_term  # Restore

    # Verify no use_error_term deprecation warning was triggered
    use_error_term_warnings = [w for w in recwarn if "use_error_term" in str(w.message)]
    assert len(use_error_term_warnings) == 0


def test_run_with_cache_with_saes_with_use_error_term(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that run_with_cache_with_saes correctly handles use_error_term."""
    act_name = hooked_sae.cfg.metadata.hook_name
    original_use_error_term = hooked_sae.use_error_term

    _, cache = model.run_with_cache_with_saes(
        prompt, saes=[hooked_sae], use_error_term=True
    )
    assert hooked_sae.use_error_term == original_use_error_term
    assert len(model._acts_to_saes) == 0
    assert act_name + ".hook_sae_acts_post" in cache


def test_use_error_term_restoration_after_exception(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that use_error_term is restored even if an exception occurs."""
    original_use_error_term = hooked_sae.use_error_term

    try:
        with model.saes(saes=[hooked_sae], use_error_term=True):
            raise Exception("Test exception")
    except Exception:
        pass

    assert hooked_sae.use_error_term == original_use_error_term
    assert len(model._acts_to_saes) == 0


def test_add_sae_with_use_error_term_true(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that add_sae with use_error_term=True doesn't change the model output."""
    # Get output without SAE
    output_without_sae = get_logits(model(prompt))

    # Add SAE with use_error_term=True
    model.add_sae(hooked_sae, use_error_term=True)
    output_with_sae = get_logits(model(prompt))

    # Compare outputs
    assert_close(output_without_sae, output_with_sae, atol=1e-4)

    # Clean up
    model.reset_saes()


def test_run_with_saes_use_error_term_true(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that run_with_saes with use_error_term=True doesn't change the model output."""
    # Get output without SAE
    output_without_sae = get_logits(model(prompt))

    # Run with SAE and use_error_term=True
    output_with_sae = get_logits(
        model.run_with_saes(prompt, saes=[hooked_sae], use_error_term=True)
    )

    # Compare outputs
    assert_close(output_without_sae, output_with_sae, atol=1e-4)


def test_run_with_cache_with_saes_use_error_term_true(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that run_with_cache_with_saes with use_error_term=True doesn't change the model output."""
    # Get output without SAE
    output_without_sae, _ = model.run_with_cache(prompt)
    output_without_sae = get_logits(output_without_sae)

    # Run with SAE and use_error_term=True
    output_with_sae, cache_with_sae = model.run_with_cache_with_saes(
        prompt, saes=[hooked_sae], use_error_term=True
    )
    output_with_sae = get_logits(output_with_sae)

    # Compare outputs - with use_error_term=True, final outputs should match
    assert_close(output_without_sae, output_with_sae, atol=1e-4)

    # Verify that the cache contains the SAE activations
    assert hooked_sae.cfg.metadata.hook_name + ".hook_sae_acts_post" in cache_with_sae


def test_add_sae_with_use_error_term_false(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that add_sae with use_error_term=False changes the model output."""
    # Get output without SAE
    output_without_sae = get_logits(model(prompt))

    # Add SAE with use_error_term=False
    model.add_sae(hooked_sae, use_error_term=False)
    output_with_sae = get_logits(model(prompt))

    # Compare outputs - they should be different
    assert_not_close(output_without_sae, output_with_sae, atol=1e-5)

    # Clean up
    model.reset_saes()


def test_run_with_saes_use_error_term_false(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that run_with_saes with use_error_term=False changes the model output."""
    # Get output without SAE
    output_without_sae = get_logits(model(prompt))

    # Run with SAE and use_error_term=False
    output_with_sae = get_logits(
        model.run_with_saes(prompt, saes=[hooked_sae], use_error_term=False)
    )

    # Compare outputs - they should be different
    assert_not_close(output_without_sae, output_with_sae, atol=1e-4)


def test_run_with_cache_with_saes_use_error_term_false(
    model: HookedSAETransformer,
    hooked_sae: SAE,
):
    """Verifies that run_with_cache_with_saes with use_error_term=False changes the model output."""
    # Get output without SAE
    output_without_sae, cache_without_sae = model.run_with_cache(prompt)
    output_without_sae = get_logits(output_without_sae)

    # Run with SAE and use_error_term=False
    output_with_sae, cache_with_sae = model.run_with_cache_with_saes(
        prompt, saes=[hooked_sae], use_error_term=False
    )
    output_with_sae = get_logits(output_with_sae)

    # Compare outputs - they should be different
    assert_not_close(output_without_sae, output_with_sae, atol=1e-4)

    # Verify that the cache contains the SAE activations
    assert hooked_sae.cfg.metadata.hook_name + ".hook_sae_acts_post" in cache_with_sae

    # Verify that the activations at the SAE hook point are different in both caches
    assert_not_close(
        cache_without_sae[hooked_sae.cfg.metadata.hook_name],
        cache_with_sae[hooked_sae.cfg.metadata.hook_name + ".hook_sae_output"],
        atol=1e-5,
    )


def test_HookedSAETransformer_works_with_hook_z_saes():
    sae = SAE.from_pretrained("gpt2-small-hook-z-kk", "blocks.2.hook_z", device="cpu")
    model = HookedSAETransformer.from_pretrained("gpt2", device="cpu")
    logits_sans_sae = model(prompt)
    logits, cache = model.run_with_cache_with_saes(
        prompt, saes=[sae], use_error_term=False
    )
    assert_not_close(logits, logits_sans_sae, atol=1e-4)
    assert cache[sae.cfg.metadata.hook_name + ".hook_sae_output"] is not None
    expected_shape = (1, 4, 12, 64)  # due to hook_z reshaping
    assert (
        cache[sae.cfg.metadata.hook_name + ".hook_sae_output"].shape == expected_shape
    )


def test_HookedSAETransformer_adds_hook_in_to_mlp():
    model = HookedSAETransformer.from_pretrained("gpt2", device="cpu")
    _, cache = model.run_with_cache(prompt)
    for n in range(model.cfg.n_layers):
        assert f"blocks.{n}.mlp.hook_in" in cache
        assert cache[f"blocks.{n}.mlp.hook_in"].shape == (1, 4, 768)


def test_HookedSAETransformer_works_with_attn_only_models():
    cfg = HookedTransformerConfig(
        n_layers=1, d_model=2, n_ctx=2, d_head=1, d_vocab=3, attn_only=True
    )
    model = HookedSAETransformer(cfg)
    _, cache = model.run_with_cache(torch.tensor([[0, 1]]))
    assert not any(name.endswith("mlp.hook_in") for name in cache)


# ============================================================================
# Transcoder Tests
# ============================================================================


def get_transcoder(model: HookedTransformer) -> Transcoder:
    """Create a transcoder: blocks.0.mlp.hook_in -> blocks.0.hook_mlp_out."""
    cfg = TranscoderConfig(
        d_in=model.cfg.d_model,
        d_sae=model.cfg.d_model * 2,
        d_out=model.cfg.d_model,
        apply_b_dec_to_input=False,
        metadata=SAEMetadata(
            hook_name="blocks.0.mlp.hook_in",
            hook_name_out="blocks.0.hook_mlp_out",
        ),
    )
    return Transcoder(cfg)


@pytest.fixture(scope="module")
def transcoder(model: HookedTransformer) -> Transcoder:
    return get_transcoder(model)


def test_add_transcoder_changes_output(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    model.add_sae(transcoder)
    assert len(model._acts_to_saes) == 1
    logits_with_transcoder = model(prompt)
    assert_not_close(original_logits, logits_with_transcoder)
    model.reset_saes()


def test_transcoder_with_error_term_preserves_output(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    model.add_sae(transcoder, use_error_term=True)
    assert len(model._acts_to_saes) == 1
    logits_with_transcoder = model(prompt)
    model.reset_saes()
    assert_close(original_logits, logits_with_transcoder, atol=1e-4)


def test_transcoder_reset_removes_transcoder(
    model: HookedSAETransformer,
    transcoder: Transcoder,
):
    act_name = transcoder.cfg.metadata.hook_name
    model.add_sae(transcoder)
    assert len(model._acts_to_saes) == 1
    assert act_name in model._acts_to_saes
    model.reset_saes()
    assert len(model._acts_to_saes) == 0
    assert isinstance(get_deep_attr(model, act_name), HookPoint)


def test_transcoder_context_manager(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    act_name = transcoder.cfg.metadata.hook_name

    assert len(model._acts_to_saes) == 0
    with model.saes(saes=[transcoder]):
        assert len(model._acts_to_saes) == 1
        assert act_name in model._acts_to_saes
        logits_with_transcoder = model(prompt)
        assert_not_close(original_logits, logits_with_transcoder)

    assert len(model._acts_to_saes) == 0
    assert isinstance(get_deep_attr(model, act_name), HookPoint)


def test_transcoder_context_manager_with_error_term(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    with model.saes(saes=[transcoder], use_error_term=True):
        logits_with_transcoder = model(prompt)
        assert_close(original_logits, logits_with_transcoder, atol=1e-4)

    assert len(model._acts_to_saes) == 0


def test_add_sae_replacing_transcoder_detaches_it_from_output_hook(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    sae = get_hooked_sae(model, "blocks.0.mlp.hook_in")
    model.add_sae(transcoder)
    model.add_sae(sae, use_error_term=True)
    assert_close(model(prompt), original_logits, atol=1e-4)

    model.reset_saes()
    assert isinstance(get_deep_attr(model, "blocks.0.hook_mlp_out"), HookPoint)
    assert_close(model(prompt), original_logits, atol=1e-4)


def test_add_transcoder_replacing_sae_detaches_it_from_input_hook(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    _, clean_cache = model.run_with_cache(prompt)
    sae = get_hooked_sae(model, "blocks.0.mlp.hook_in")
    model.add_sae(sae)
    model.add_sae(transcoder, use_error_term=True)
    _, cache = model.run_with_cache(prompt)
    assert_close(
        cache["blocks.0.hook_mlp_out.hook_sae_output"]
        - cache["blocks.0.hook_mlp_out.hook_sae_error"],
        transcoder(clean_cache["blocks.0.mlp.hook_in"]),
        atol=1e-4,
    )

    model.reset_saes()
    assert isinstance(get_deep_attr(model, "blocks.0.mlp.hook_in"), HookPoint)
    assert_close(model(prompt), original_logits, atol=1e-4)


@pytest.mark.parametrize("removal", ["run_with_saes", "reset_saes", "saes_context"])
def test_removing_transcoder_keeps_user_permanent_hooks_on_its_input_hook(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
    removal: str,
):
    steering = torch.randn(model.cfg.d_model)
    model.add_perma_hook(
        "blocks.0.mlp.hook_in",
        lambda x, hook: x + steering,  # noqa: ARG005
    )
    try:
        steered_logits = model(prompt)
        assert_not_close(steered_logits, original_logits)

        if removal == "run_with_saes":
            model.run_with_saes(prompt, saes=[transcoder])
        elif removal == "reset_saes":
            model.add_sae(transcoder)
            model.reset_saes()
        else:
            with model.saes(saes=[transcoder]):
                model(prompt)

        # Only the transcoder's own input capture hook is removed
        assert_close(model(prompt), steered_logits)
    finally:
        model.reset_hooks(including_permanent=True)
    assert_close(model(prompt), original_logits)


@pytest.mark.parametrize("transcoder_first", [False, True])
def test_sae_and_transcoder_sharing_output_hook_replace_each_other(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
    transcoder_first: bool,
):
    sae = get_hooked_sae(model, "blocks.0.hook_mlp_out")
    first, second = (transcoder, sae) if transcoder_first else (sae, transcoder)

    model.add_sae(second)
    logits_second_only = model(prompt)
    model.reset_saes()

    model.add_sae(first)
    model.add_sae(second)
    # The SAE added last replaces the one already at blocks.0.hook_mlp_out
    assert list(model._acts_to_saes) == [second.cfg.metadata.hook_name]
    assert_close(model(prompt), logits_second_only)

    model.reset_saes()
    assert len(model._acts_to_saes) == 0
    assert_close(model(prompt), original_logits)


def test_saes_context_restores_sae_replaced_at_transcoder_output_hook(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    sae = get_hooked_sae(model, "blocks.0.hook_mlp_out")
    model.add_sae(sae)
    sae_logits = model(prompt)

    with model.saes(saes=[transcoder]):
        assert list(model._acts_to_saes) == ["blocks.0.mlp.hook_in"]

    assert list(model._acts_to_saes) == ["blocks.0.hook_mlp_out"]
    assert_close(model(prompt), sae_logits)
    model.reset_saes()
    assert_close(model(prompt), original_logits)


def test_transcoder_run_with_cache(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    # For transcoders, the wrapper is placed at output_hook with SAE as submodule
    output_hook = transcoder.cfg.metadata.hook_name_out

    logits_with_transcoder, cache = model.run_with_cache_with_saes(
        prompt, saes=[transcoder]
    )
    assert_not_close(original_logits, logits_with_transcoder)
    assert isinstance(cache, ActivationCache)
    # Hooks are copied directly to wrapper, so cache key doesn't include .sae. prefix
    assert output_hook + ".hook_sae_acts_post" in cache
    assert len(model._acts_to_saes) == 0


def test_transcoder_activations_match_manual_calculation(
    model: HookedSAETransformer,
    transcoder: Transcoder,
):
    input_hook = transcoder.cfg.metadata.hook_name
    output_hook = transcoder.cfg.metadata.hook_name_out
    assert output_hook is not None

    # Get activations without transcoder inserted
    _, cache_no_transcoder = model.run_with_cache(prompt)
    mlp_input = cache_no_transcoder[input_hook]

    # Get transcoder activations with transcoder inserted
    model.add_sae(transcoder)
    _, cache_with_transcoder = model.run_with_cache(prompt)
    model.reset_saes()

    # Manually compute transcoder encode/decode
    manual_transcoder_acts = transcoder.encode(mlp_input)
    manual_transcoder_output = transcoder.decode(manual_transcoder_acts)

    # Compare cached activations with manual calculation
    cached_transcoder_acts = cache_with_transcoder[output_hook + ".hook_sae_acts_post"]
    assert_close(manual_transcoder_acts, cached_transcoder_acts)

    # Compare cached output with manual calculation
    # This verifies the output hook location is correctly overridden
    cached_transcoder_output = cache_with_transcoder[output_hook + ".hook_sae_recons"]
    assert_close(manual_transcoder_output, cached_transcoder_output)


def test_skip_transcoder_output_includes_skip_connection(
    model: HookedSAETransformer,
):
    transcoder = SkipTranscoder(
        SkipTranscoderConfig(
            d_in=model.cfg.d_model,
            d_sae=model.cfg.d_model * 2,
            d_out=model.cfg.d_model,
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(
                hook_name="blocks.0.mlp.hook_in",
                hook_name_out="blocks.0.hook_mlp_out",
            ),
        )
    )
    random_params(transcoder)
    _, clean_cache = model.run_with_cache(prompt)
    expected_output = transcoder(clean_cache["blocks.0.mlp.hook_in"])

    _, cache = model.run_with_cache_with_saes(prompt, saes=[transcoder])
    assert_close(cache["blocks.0.hook_mlp_out.hook_sae_output"], expected_output)

    _, cache = model.run_with_cache_with_saes(
        prompt, saes=[transcoder], use_error_term=True
    )
    assert_close(
        cache["blocks.0.hook_mlp_out.hook_sae_error"],
        clean_cache["blocks.0.hook_mlp_out"] - expected_output,
    )


def test_mixed_sae_and_transcoder(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    sae = get_hooked_sae(model, "blocks.0.hook_resid_pre")
    transcoder_act_name = transcoder.cfg.metadata.hook_name
    sae_act_name = sae.cfg.metadata.hook_name

    model.add_sae(sae)
    model.add_sae(transcoder)
    assert len(model._acts_to_saes) == 2
    assert sae_act_name in model._acts_to_saes
    assert transcoder_act_name in model._acts_to_saes

    logits = model(prompt)
    assert_not_close(original_logits, logits)
    model.reset_saes()
    assert len(model._acts_to_saes) == 0


def test_run_with_saes_with_transcoder(
    model: HookedSAETransformer,
    transcoder: Transcoder,
    original_logits: torch.Tensor,
):
    logits = model.run_with_saes(prompt, saes=[transcoder])
    assert_not_close(original_logits, logits)
    assert len(model._acts_to_saes) == 0


def test_transcoder_gradients_flow(model: HookedSAETransformer, transcoder: Transcoder):
    model.add_sae(transcoder, use_error_term=False)
    output = model(prompt)
    loss = output.sum()
    loss.backward()

    assert transcoder.W_enc.grad is not None
    assert transcoder.W_dec.grad is not None
    assert transcoder.W_enc.grad.abs().sum() > 0
    assert transcoder.W_dec.grad.abs().sum() > 0

    transcoder.zero_grad()
    model.reset_saes()


def test_transcoder_with_error_term_gradients_flow(
    model: HookedSAETransformer, transcoder: Transcoder
):
    model.add_sae(transcoder, use_error_term=True)
    output = model(prompt)
    loss = output.sum()
    loss.backward()

    assert transcoder.W_enc.grad is not None
    assert transcoder.W_dec.grad is not None
    assert transcoder.W_enc.grad.abs().sum() > 0
    assert transcoder.W_dec.grad.abs().sum() > 0

    transcoder.zero_grad()
    model.reset_saes()


def test_multiple_chained_transcoders_get_gradients():
    """Test that multiple transcoders in sequence all receive gradients correctly."""
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")

    # Create transcoders for layers 0, 1, and 2
    transcoders = []
    for layer in range(3):
        cfg = TranscoderConfig(
            d_in=model.cfg.d_model,
            d_sae=model.cfg.d_model * 2,
            d_out=model.cfg.d_model,
            apply_b_dec_to_input=False,
            metadata=SAEMetadata(
                hook_name=f"blocks.{layer}.mlp.hook_in",
                hook_name_out=f"blocks.{layer}.hook_mlp_out",
            ),
        )
        transcoders.append(Transcoder(cfg))

    # Attach all transcoders
    for tc in transcoders:
        model.add_sae(tc)

    assert len(model._acts_to_saes) == 3

    # Forward and backward pass
    output = model(prompt)
    loss = output.sum()
    loss.backward()

    # Verify all transcoders got gradients
    for i, tc in enumerate(transcoders):
        assert tc.W_enc.grad is not None, f"Transcoder {i} W_enc has no gradient"
        assert tc.W_dec.grad is not None, f"Transcoder {i} W_dec has no gradient"
        assert tc.W_enc.grad.abs().sum() > 0, f"Transcoder {i} W_enc gradient is zero"
        assert tc.W_dec.grad.abs().sum() > 0, f"Transcoder {i} W_dec gradient is zero"
        tc.zero_grad()

    model.reset_saes()


def test_multiple_saes_get_gradients():
    """Test that multiple SAEs attached simultaneously all receive gradients correctly."""
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")

    # Create SAEs for different hook points across layers
    hook_names = [
        "blocks.0.hook_mlp_out",
        "blocks.1.hook_mlp_out",
        "blocks.2.hook_resid_pre",
    ]
    saes = []
    for hook_name in hook_names:
        cfg = StandardSAEConfig(
            d_in=model.cfg.d_model,
            d_sae=model.cfg.d_model * 2,
            metadata=SAEMetadata(hook_name=hook_name),
        )
        saes.append(StandardSAE(cfg))

    # Attach all SAEs
    for sae in saes:
        model.add_sae(sae)

    assert len(model._acts_to_saes) == 3

    # Forward and backward pass
    output = model(prompt)
    loss = output.sum()
    loss.backward()

    # Verify all SAEs got gradients
    for i, sae in enumerate(saes):
        assert sae.W_enc.grad is not None, f"SAE {i} W_enc has no gradient"
        assert sae.W_dec.grad is not None, f"SAE {i} W_dec has no gradient"
        assert sae.W_enc.grad.abs().sum() > 0, f"SAE {i} W_enc gradient is zero"
        assert sae.W_dec.grad.abs().sum() > 0, f"SAE {i} W_dec gradient is zero"
        sae.zero_grad()

    model.reset_saes()


def test_error_term_unchanged_when_latents_ablated():
    model = HookedSAETransformer.from_pretrained(MODEL, device="cpu")
    act_name = "blocks.0.hook_mlp_out"

    sae_cfg = StandardSAEConfig(
        d_in=model.cfg.d_model,
        d_sae=model.cfg.d_model * 2,
        metadata=SAEMetadata(hook_name=act_name),
    )
    sae = StandardSAE(sae_cfg)

    # Run without intervention to get baseline error term
    output_baseline, cache_baseline = model.run_with_cache_with_saes(
        prompt, saes=[sae], use_error_term=True
    )

    error_baseline = cache_baseline[act_name + ".hook_sae_error"]
    acts_baseline = cache_baseline[act_name + ".hook_sae_acts_post"]

    # Verify baseline has non-zero activations
    assert acts_baseline.abs().sum() > 0, "Baseline should have non-zero latents"

    # Define hook to ablate all latents to zero
    def ablate_latents(tensor: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        return tensor * 0

    # Run with ablation intervention using context manager for hooks + cache
    model.add_sae(sae, use_error_term=True)
    with model.hooks(fwd_hooks=[(act_name + ".hook_sae_acts_post", ablate_latents)]):
        output_ablated, cache_ablated = model.run_with_cache(prompt)
    model.reset_saes()

    error_ablated = cache_ablated[act_name + ".hook_sae_error"]
    acts_ablated = cache_ablated[act_name + ".hook_sae_acts_post"]

    # Verify latents are all zero after ablation
    assert acts_ablated.abs().sum() == 0, "Ablated latents should be all zero"

    # Verify error term is unchanged despite ablation
    assert_close(error_ablated, error_baseline, atol=1e-5)

    # Verify outputs changed (ablation had an effect on reconstruction)
    assert not torch.allclose(output_ablated, output_baseline, atol=1e-5)


# ============================================================================
# exclude_special_tokens Tests
# ============================================================================


def test_exclude_special_tokens_stored_on_wrapper(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    model.add_sae(hooked_sae, exclude_special_tokens=True)
    wrapper = get_deep_attr(model, act_name)
    assert isinstance(wrapper, _SAEWrapper)
    assert wrapper.exclude_special_tokens is True
    model.reset_saes()

    model.add_sae(hooked_sae, exclude_special_tokens=[1, 2, 3])
    wrapper = get_deep_attr(model, act_name)
    assert wrapper.exclude_special_tokens == [1, 2, 3]
    model.reset_saes()

    model.add_sae(hooked_sae, exclude_special_tokens=False)
    wrapper = get_deep_attr(model, act_name)
    assert wrapper.exclude_special_tokens is False
    model.reset_saes()


def test_exclude_special_tokens_context_manager_stores_setting(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name
    with model.saes(saes=[hooked_sae], exclude_special_tokens=True):
        wrapper = get_deep_attr(model, act_name)
        assert isinstance(wrapper, _SAEWrapper)
        assert wrapper.exclude_special_tokens is True
    assert len(model._acts_to_saes) == 0


def test_exclude_special_tokens_bypasses_bos_position(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    _, cache_no_sae = model.run_with_cache(prompt, prepend_bos=True)
    _, cache_with_exclusion = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=True,
        prepend_bos=True,
    )

    # hook_sae_output at BOS (position 0) must equal the original activation
    # because BOS is excluded and the wrapper restores original_output there
    sae_out_at_bos = cache_with_exclusion[act_name + ".hook_sae_output"][:, 0, ...]
    original_at_bos = cache_no_sae[act_name][:, 0, ...]
    assert_close(sae_out_at_bos, original_at_bos, atol=1e-5)


def test_exclude_special_tokens_false_applies_sae_at_bos(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    _, cache_no_sae = model.run_with_cache(prompt, prepend_bos=True)
    _, cache_with_sae = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=False,
        prepend_bos=True,
    )

    # With no exclusion, BOS position is also reconstructed by the SAE
    sae_out_at_bos = cache_with_sae[act_name + ".hook_sae_output"][:, 0, ...]
    original_at_bos = cache_no_sae[act_name][:, 0, ...]
    assert_not_close(sae_out_at_bos, original_at_bos)


def test_exclude_specific_token_ids_bypasses_those_positions(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    tokens = model.to_tokens(prompt, prepend_bos=True)
    target_token_id = int(tokens[0, 1].item())

    _, cache_no_sae = model.run_with_cache(prompt, prepend_bos=True)
    _, cache_with_exclusion = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=[target_token_id],
        prepend_bos=True,
    )

    # Position 1 has the excluded token — must match original
    assert_close(
        cache_with_exclusion[act_name + ".hook_sae_output"][:, 1, ...],
        cache_no_sae[act_name][:, 1, ...],
        atol=1e-5,
    )


def test_exclude_special_tokens_run_with_saes(
    model: HookedSAETransformer, hooked_sae: SAE
):
    logits = model.run_with_saes(
        prompt, saes=[hooked_sae], use_error_term=True, exclude_special_tokens=True
    )
    assert logits is not None
    assert len(model._acts_to_saes) == 0


def test_exclude_special_tokens_run_with_cache_with_saes(
    model: HookedSAETransformer, hooked_sae: SAE
):
    logits, cache = model.run_with_cache_with_saes(
        prompt, saes=[hooked_sae], use_error_term=True, exclude_special_tokens=True
    )
    assert logits is not None
    act_name = hooked_sae.cfg.metadata.hook_name
    assert act_name + ".hook_sae_acts_post" in cache
    assert len(model._acts_to_saes) == 0


def test_exclude_special_tokens_run_with_hooks_with_saes(
    model: HookedSAETransformer, hooked_sae: SAE
):
    c = Counter()
    act_name = hooked_sae.cfg.metadata.hook_name
    logits = model.run_with_hooks_with_saes(
        prompt,
        saes=[hooked_sae],
        fwd_hooks=[(act_name + ".hook_sae_acts_post", c.inc)],
        exclude_special_tokens=True,
    )
    assert logits is not None
    assert c.count == 1
    assert len(model._acts_to_saes) == 0


def test_exclude_special_tokens_restored_after_context_exit(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    model.add_sae(hooked_sae, exclude_special_tokens=True)
    assert model._acts_to_saes[act_name].exclude_special_tokens is True

    second_sae = SAE.from_dict(hooked_sae.cfg.to_dict())  # type: ignore
    with model.saes(saes=[second_sae], exclude_special_tokens=False):
        assert model._acts_to_saes[act_name].exclude_special_tokens is False

    # Original wrapper (exclude_special_tokens=True) should be restored
    assert model._acts_to_saes[act_name].exclude_special_tokens is True
    model.reset_saes()


def test_exclude_special_tokens_empty_list_applies_sae_everywhere(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    _, cache_empty_exclude = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=[],
        prepend_bos=True,
    )
    _, cache_no_exclude = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=False,
        prepend_bos=True,
    )

    # Both empty-list and False should produce identical SAE outputs
    assert_close(
        cache_empty_exclude[act_name + ".hook_sae_output"],
        cache_no_exclude[act_name + ".hook_sae_output"],
        atol=1e-6,
    )


def test_exclude_special_tokens_zeroes_sae_error_at_excluded_positions(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name

    _, cache = model.run_with_cache_with_saes(
        prompt,
        saes=[hooked_sae],
        use_error_term=True,
        exclude_special_tokens=True,
        prepend_bos=True,
    )

    error = cache[act_name + ".hook_sae_error"]
    # BOS (position 0) is excluded, so it has no SAE error
    assert torch.all(error[:, 0, ...] == 0)
    # Non-excluded positions still have a real error term
    assert error[:, 1:, ...].abs().sum() > 0


def test_exclude_special_tokens_mask_cleared_after_forward(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae, exclude_special_tokens=True)
    wrapper = model._acts_to_saes[act_name]

    model(prompt)

    assert wrapper._token_mask is None
    model.reset_saes()


def test_exclude_special_tokens_mask_cleared_when_forward_raises(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name
    model.add_sae(hooked_sae, exclude_special_tokens=True)
    wrapper = model._acts_to_saes[act_name]

    def raise_error(tensor: torch.Tensor, hook: HookPoint) -> torch.Tensor:  # noqa: ARG001
        raise RuntimeError("boom")

    # hook_embed fires before any SAE wrapper, so the wrapper never runs and
    # only the context manager can clean up the mask
    with pytest.raises(RuntimeError, match="boom"):
        model.run_with_hooks(prompt, fwd_hooks=[("hook_embed", raise_error)])

    assert wrapper._token_mask is None
    model.reset_saes()


def test_exclude_special_tokens_with_token_tensor_input(
    model: HookedSAETransformer, hooked_sae: SAE
):
    act_name = hooked_sae.cfg.metadata.hook_name
    tokens = model.to_tokens(prompt, prepend_bos=True)

    _, cache_no_sae = model.run_with_cache(tokens)
    _, cache_with_exclusion = model.run_with_cache_with_saes(
        tokens,
        saes=[hooked_sae],
        use_error_term=False,
        exclude_special_tokens=True,
    )

    # BOS position must match the original activation even when the input is
    # already a token tensor rather than a string
    assert_close(
        cache_with_exclusion[act_name + ".hook_sae_output"][:, 0, ...],
        cache_no_sae[act_name][:, 0, ...],
        atol=1e-5,
    )
