import pytest
import torch

from sae_lens.registry import (
    SAE_CLASS_REGISTRY,
    SAE_TRAINING_CLASS_REGISTRY,
    get_sae_class,
    get_sae_training_class,
)
from sae_lens.saes.bsf import BSF
from tests.helpers import (
    build_sae_cfg_for_arch,
    build_sae_training_cfg_for_arch,
    random_params,
)

BSF_ARCHITECTURES = [
    (arch, False)
    for arch, (sae_class, _) in SAE_CLASS_REGISTRY.items()
    if issubclass(sae_class, BSF)
] + [
    (arch, True)
    for arch, (sae_class, _) in SAE_TRAINING_CLASS_REGISTRY.items()
    if issubclass(sae_class, BSF)
]


@pytest.mark.parametrize(("architecture", "training"), BSF_ARCHITECTURES)
@torch.no_grad()
def test_BSF_active_latents_form_whole_blocks_of_latent_block_ids(
    architecture: str, training: bool
):
    if training:
        cfg = build_sae_training_cfg_for_arch(architecture)
        sae = get_sae_training_class(architecture)[0](cfg)
    else:
        cfg = build_sae_cfg_for_arch(architecture)
        sae = get_sae_class(architecture)[0](cfg)
    assert isinstance(sae, BSF)
    random_params(sae)
    sae.W_enc.data -= 0.5

    active = sae.encode(0.2 * torch.randn(1000, cfg.d_in)) != 0

    # some blocks must fire and some not, otherwise the check below is vacuous
    assert 0 < active.float().mean() < 1
    block_ids = sae.latent_block_ids
    assert block_ids.unique().tolist() == list(range(cfg.d_sae // 4))
    for block_id in range(cfg.d_sae // 4):
        block_active = active[:, block_ids == block_id]
        assert block_active.shape[-1] == 4
        assert (block_active.all(dim=-1) == block_active.any(dim=-1)).all()
