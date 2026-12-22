"""BeFOND SAEs (https://arxiv.org/abs/2610.07389), for inference only."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

from sae_lens.saes.sae import SAE, SAEConfig


@dataclass
class BeFONDSAEConfig(SAEConfig):
    """
    Configuration for BeFOND SAE inference.

    BeFOND has no learned encoder. Each latent is a Bernoulli variable with a learned
    prior, and the input is modelled as ``b_dec + (z * decoder_norms) @ W_dec`` plus
    Gaussian noise with precision ``noise_precision``. Encoding runs
    ``n_inference_steps`` steps of natural-gradient inference on the latents' logits
    (BeFOND's ETD1 integrator with one update per step) and reads out the posterior
    probabilities above 0.5, scaled by ``decoder_norms``.

    Args:
        n_inference_steps: Number of inference steps.
        inference_step_size: ETD1 step size ``h``. Use ``math.inf`` for the
            infinite-step limit.
        prior_retention: How much of the current posterior is kept as the prior for
            the next step; the rest is the learned prior. 1 keeps all of it.
        kl_beta: Weight of the KL term in the free energy that inference minimizes.
    """

    n_inference_steps: int = 10
    inference_step_size: float = 1.5
    prior_retention: float = 0.999
    kl_beta: float = 1.0
    apply_b_dec_to_input: bool = False

    @override
    def __post_init__(self):
        super().__post_init__()
        # Inference uses the input and b_dec itself, so neither can be changed first
        if self.apply_b_dec_to_input:
            raise ValueError("BeFOND SAEs require apply_b_dec_to_input=False")
        if self.normalize_activations != "none":
            raise ValueError("BeFOND SAEs require normalize_activations='none'")

    @override
    @classmethod
    def architecture(cls) -> str:
        return "befond"


class BeFONDSAE(SAE[BeFONDSAEConfig]):
    """
    An inference-only BeFOND SAE.

    The original model works on whitened activations with a diagonal noise variance.
    Its whitening is folded into the parameters here, so W_dec and b_dec are in the
    model's activation space, and the noise becomes a full Gaussian with precision
    ``noise_precision`` (d_in, d_in). W_dec has unit-norm rows, and an active feature's
    activation is its posterior probability, in (0.5, 1], times its decoder norm.
    """

    W_dec: nn.Parameter
    decoder_norms: nn.Parameter
    b_dec: nn.Parameter
    prior_logits: nn.Parameter
    noise_precision: nn.Parameter

    @override
    def initialize_weights(self) -> None:
        d_in, d_sae = self.cfg.d_in, self.cfg.d_sae
        dtype, device = self.dtype, self.device
        w_dec_data = torch.empty(d_sae, d_in, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(w_dec_data)
        norms = w_dec_data.norm(dim=-1)
        self.W_dec = nn.Parameter(w_dec_data / norms[:, None])
        self.decoder_norms = nn.Parameter(norms)
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=dtype, device=device))
        self.prior_logits = nn.Parameter(torch.zeros(d_sae, dtype=dtype, device=device))
        self.noise_precision = nn.Parameter(torch.eye(d_in, dtype=dtype, device=device))

    @override
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        logits = self.hook_sae_acts_pre(self._infer_logits(sae_in))
        probs = torch.exp(-F.softplus(-logits))
        return self.hook_sae_acts_post(probs * (probs > 0.5) * self.decoder_norms)

    def _infer_logits(self, sae_in: torch.Tensor) -> torch.Tensor:
        beta, h = self.cfg.kl_beta, self.cfg.inference_step_size
        gain = 1 / beta if math.isinf(h) else -math.expm1(-beta * h) / beta
        retention = self.cfg.prior_retention
        norms = self.decoder_norms
        # Diagonal of D @ noise_precision @ D.T, where D = norms[:, None] * W_dec,
        # without the (d_sae, d_sae) matrix
        gram_diagonal = norms**2 * (
            (self.W_dec @ self.noise_precision) * self.W_dec
        ).sum(dim=-1)
        x = sae_in.reshape(-1, self.cfg.d_in)
        logits = self.prior_logits.expand(len(x), -1)
        for _ in range(self.cfg.n_inference_steps):
            reference = retention * logits + (1 - retention) * self.prior_logits
            probs = torch.exp(-F.softplus(-logits))
            complement = torch.exp(-F.softplus(logits))
            residual = x - ((probs * norms) @ self.W_dec + self.b_dec)
            direction = (
                residual @ self.noise_precision @ self.W_dec.T * norms
                - beta * (logits - reference)
                - 0.5 * gram_diagonal * (complement - probs)
            )
            logits = logits + gain * direction
        return logits.reshape(*sae_in.shape[:-1], self.cfg.d_sae)

    @override
    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)

    @override
    def fold_W_dec_norm(self) -> None:
        raise NotImplementedError("Folding W_dec_norm is not supported for BeFOND SAEs")

    @override
    def fold_activation_norm_scaling_factor(self, scaling_factor: float) -> None:
        raise NotImplementedError(
            "Folding activation norm scaling factor is not supported for BeFOND SAEs"
        )

    @override
    def fold_activation_whitening(
        self,
        mean: torch.Tensor,
        whitening_matrix: torch.Tensor,
        unwhitening_matrix: torch.Tensor,
    ) -> None:
        raise NotImplementedError(
            "Folding activation whitening is not supported for BeFOND SAEs"
        )
