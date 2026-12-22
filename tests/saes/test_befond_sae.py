import math
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from sae_lens.saes.befond_sae import BeFONDSAE
from sae_lens.saes.sae import SAE
from tests.helpers import assert_close, build_befond_sae_cfg


def _build_befond_sae(d_in: int = 8, d_sae: int = 16, **cfg_kwargs: Any) -> BeFONDSAE:
    sae = BeFONDSAE(
        build_befond_sae_cfg(
            d_in=d_in,
            d_sae=d_sae,
            dtype="float64",
            **{"inference_step_size": 1.5, **cfg_kwargs},
        )
    )
    with torch.no_grad():
        W_dec = torch.randn(d_sae, d_in) / d_in**0.5
        sae.W_dec.copy_(W_dec / W_dec.norm(dim=-1, keepdim=True))
        sae.decoder_norms.copy_(W_dec.norm(dim=-1))
        sae.b_dec.copy_(torch.randn(d_in))
        sae.prior_logits.copy_(torch.randn(d_sae))
        a = torch.randn(d_in, d_in)
        sae.noise_precision.copy_(a @ a.T / d_in + torch.eye(d_in))
    return sae


def test_BeFONDSAE_encodes_each_token_independently_of_its_batch():
    sae = _build_befond_sae()
    x = torch.randn(3, 5, sae.cfg.d_in, dtype=torch.float64)

    feature_acts = sae.encode(x)
    per_token = torch.stack(
        [sae.encode(token) for token in x.reshape(-1, 1, sae.cfg.d_in)]
    )

    assert feature_acts.shape == (3, 5, sae.cfg.d_sae)
    assert 0 < (feature_acts > 0).float().mean() < 1
    assert_close(feature_acts, per_token.reshape(3, 5, sae.cfg.d_sae))


def test_BeFONDSAE_save_and_load_round_trip(tmp_path: Path):
    sae = _build_befond_sae(inference_step_size=math.inf, kl_beta=1.5)
    sae.save_model(tmp_path)

    loaded = SAE.load_from_disk(tmp_path, device="cpu")

    assert isinstance(loaded, BeFONDSAE)
    assert loaded.cfg.inference_step_size == math.inf
    assert loaded.cfg.kl_beta == 1.5
    x = torch.randn(10, sae.cfg.d_in, dtype=torch.float64)
    assert_close(loaded.encode(x), sae.encode(x))
    assert_close(loaded.noise_precision, sae.noise_precision)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [{"apply_b_dec_to_input": True}, {"normalize_activations": "layer_norm"}],
)
def test_BeFONDSAEConfig_rejects_input_processing_its_inference_cannot_use(
    cfg_kwargs: dict[str, Any],
):
    with pytest.raises(ValueError, match="BeFOND SAEs require"):
        build_befond_sae_cfg(**cfg_kwargs)


@pytest.mark.parametrize(
    "fold",
    [
        lambda sae: sae.fold_W_dec_norm(),
        lambda sae: sae.fold_activation_norm_scaling_factor(2.0),
        lambda sae: sae.fold_activation_whitening(
            torch.zeros(8), torch.eye(8), torch.eye(8)
        ),
    ],
    ids=["W_dec_norm", "activation_norm_scaling_factor", "activation_whitening"],
)
def test_BeFONDSAE_folds_are_not_supported(fold: Callable[[BeFONDSAE], None]):
    with pytest.raises(NotImplementedError):
        fold(_build_befond_sae())
