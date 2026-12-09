import torch

from sae_lens.saes.befond_sae import BeFONDSAE
from tests.helpers import assert_close, build_befond_sae_cfg


def test_BeFONDSAE_encodes_each_token_independently_of_its_batch():
    d_in, d_sae = 8, 16
    sae = BeFONDSAE(
        build_befond_sae_cfg(
            d_in=d_in, d_sae=d_sae, inference_step_size=1.5, dtype="float64"
        )
    )
    with torch.no_grad():
        sae.W_dec.copy_(torch.randn(d_sae, d_in) / d_in**0.5)
        sae.b_dec.copy_(torch.randn(d_in))
        sae.prior_logits.copy_(torch.randn(d_sae))
        a = torch.randn(d_in, d_in)
        sae.noise_precision.copy_(a @ a.T / d_in + torch.eye(d_in))
    x = torch.randn(3, 5, d_in, dtype=torch.float64)

    feature_acts = sae.encode(x)
    per_token = torch.stack([sae.encode(token) for token in x.reshape(-1, 1, d_in)])

    assert feature_acts.shape == (3, 5, d_sae)
    assert 0 < (feature_acts > 0).float().mean() < 1
    assert_close(feature_acts, per_token.reshape(3, 5, d_sae))
