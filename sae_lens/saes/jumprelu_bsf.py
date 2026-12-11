"""JumpReLU block-sparse featurizers: a block is active when its norm exceeds its threshold.

Training learns a threshold per block with a straight-through estimator, like a
JumpReLU SAE, which makes this a group lasso trained with a straight-through
estimator.
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from typing_extensions import override

from sae_lens.saes.bsf import BSF, BSFConfig, TrainingBSF, TrainingBSFConfig
from sae_lens.saes.jumprelu_sae import Step, calculate_pre_act_loss
from sae_lens.saes.sae import (
    TrainCoefficientConfig,
    TrainStepInput,
    TrainStepOutput,
)


@dataclass
class JumpReLUBSFConfig(BSFConfig):
    """
    Configuration class for a JumpReLUBSF.

    Args:
        block_size (int): Number of latents per block. Inherited from BSFConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents (n_blocks * block_size).
            Inherited from SAEConfig.
    """

    @override
    @classmethod
    def architecture(cls) -> str:
        return "jumprelu_bsf"


class JumpReLUBSF(BSF[JumpReLUBSFConfig]):
    """
    An inference-only block-sparse featurizer with a JumpReLU gate on block norms.
    A block is active when the L2 norm of its pre-activations exceeds the block's
    threshold. Latents in active blocks keep their signed pre-activations, and all
    other latents are zero.
    """

    b_enc: nn.Parameter
    threshold: nn.Parameter

    @override
    def initialize_weights(self) -> None:
        super().initialize_weights()
        self.threshold = nn.Parameter(
            torch.zeros(self.cfg.n_blocks, dtype=self.dtype, device=self.device)
        )
        self.b_enc = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )

    @property
    @override
    def latent_block_ids(self) -> torch.Tensor:
        return torch.arange(self.cfg.d_sae, device=self.W_dec.device) // (
            self.cfg.block_size
        )

    @override
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)
        block_mask = (self.block_norms(hidden_pre) > self.threshold).to(
            hidden_pre.dtype
        )
        return self.hook_sae_acts_post(hidden_pre * self.expand_blocks(block_mask))

    @override
    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out_pre = feature_acts @ self.W_dec + self.b_dec
        sae_out_pre = self.hook_sae_recons(sae_out_pre)
        sae_out_pre = self.run_time_activation_norm_fn_out(sae_out_pre)
        return self.reshape_fn_out(sae_out_pre, self.d_head)

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        _fold_W_dec_norm_jumprelu_bsf(self)


@dataclass
class JumpReLUTrainingBSFConfig(TrainingBSFConfig):
    """
    Configuration class for training a JumpReLUTrainingBSF.

    Args:
        jumprelu_init_threshold (float): Initial threshold on the block norms.
        jumprelu_bandwidth (float): Bandwidth of the straight-through estimator for
            the thresholds.
        jumprelu_sparsity_loss_mode (Literal["step", "tanh", "quadratic"]): Sparsity
            loss. "step" penalizes the number of active blocks (DeepMind's L0 loss).
            "tanh" penalizes tanh(jumprelu_tanh_scale * block norm * block decoder
            Frobenius norm) summed over blocks (Anthropic's sparsity loss, a group
            lasso inside a tanh). "quadratic" penalizes the squared distance between
            the number of active blocks and target_l0 (Gemma Scope 2).
        l0_coefficient (float): Coefficient for the sparsity loss.
        l0_warm_up_steps (int): Number of warm-up steps for the sparsity loss.
        pre_act_loss_coefficient (float | None): Coefficient for Anthropic's
            pre-activation loss, which pushes the norms of dead blocks up towards
            their thresholds. Set to None to disable.
        jumprelu_tanh_scale (float): Scale inside the tanh sparsity loss. Only used
            in "tanh" mode.
        jumprelu_ste_to_input (bool): Whether the straight-through estimator also
            passes gradient to the block norms, and so to the encoder, rather than
            to the thresholds alone.
        target_l0 (float | None): Target number of active blocks for the quadratic
            sparsity loss. Must be set in "quadratic" mode, and is ignored otherwise.
        block_size (int): Number of latents per block. Inherited from BSFConfig.
        decoder_init_norm (float | None): Norm to initialize each decoder row to.
            Use None to disable. Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents (n_blocks * block_size).
            Inherited from SAEConfig.
    """

    jumprelu_init_threshold: float = 0.01
    jumprelu_bandwidth: float = 0.05
    jumprelu_sparsity_loss_mode: Literal["step", "tanh", "quadratic"] = "step"
    l0_coefficient: float = 1.0
    l0_warm_up_steps: int = 0
    pre_act_loss_coefficient: float | None = None
    jumprelu_tanh_scale: float = 4.0
    jumprelu_ste_to_input: bool = False
    target_l0: float | None = None

    @override
    def __post_init__(self):
        super().__post_init__()
        if self.jumprelu_sparsity_loss_mode == "quadratic":
            if self.target_l0 is None:
                raise ValueError(
                    "target_l0 must be set for quadratic sparsity loss mode."
                )
            if not 0 < self.target_l0 <= self.n_blocks:
                raise ValueError(
                    f"target_l0 must be greater than 0 and at most n_blocks "
                    f"({self.n_blocks}), got {self.target_l0}."
                )

    @override
    @classmethod
    def architecture(cls) -> str:
        return "jumprelu_bsf"


class JumpReLUTrainingBSF(TrainingBSF[JumpReLUTrainingBSFConfig]):
    """
    JumpReLU block-sparse featurizer with training functionality.

    Each block has a learnable threshold on the L2 norm of its pre-activations,
    trained with a straight-through estimator (a rectangle kernel of width
    jumprelu_bandwidth), as for JumpReLU SAEs. Like JumpReLUTrainingSAE, the
    threshold is parameterized directly and projected to be non-negative.
    """

    b_enc: nn.Parameter
    threshold: nn.Parameter

    def __init__(self, cfg: JumpReLUTrainingBSFConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        self.bandwidth = cfg.jumprelu_bandwidth
        # Kept in float32 whatever the BSF dtype, see JumpReLUTrainingSAE
        self.threshold = nn.Parameter(
            torch.full(
                (cfg.n_blocks,),
                cfg.jumprelu_init_threshold,
                dtype=torch.float32,
                device=self.device,
            )
        )

    @override
    def initialize_weights(self) -> None:
        super().initialize_weights()
        self.b_enc = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )

    @property
    @override
    def latent_block_ids(self) -> torch.Tensor:
        return torch.arange(self.cfg.d_sae, device=self.W_dec.device) // (
            self.cfg.block_size
        )

    @override
    def _apply(self, *args: Any, **kwargs: Any) -> "JumpReLUTrainingBSF":
        out = super()._apply(*args, **kwargs)
        # nn.Module.to() casts every float parameter, so restore the float32 threshold
        threshold = self._parameters.get("threshold")
        if threshold is not None and threshold.dtype != torch.float32:
            threshold.data = threshold.data.float()
        return out

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        # Keep the threshold non-negative, see JumpReLUTrainingSAE
        with torch.no_grad():
            self.threshold.data.clamp_(min=0.0)
        return super().training_forward_pass(step_input)

    @override
    @torch.no_grad()
    def post_optimizer_step(self) -> None:
        self.threshold.data.clamp_(min=0.0)

    @override
    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)
        block_mask = self._block_step(hidden_pre)
        feature_acts = self.hook_sae_acts_post(
            hidden_pre * self.expand_blocks(block_mask)
        )
        return feature_acts, hidden_pre

    def _block_step(self, hidden_pre: torch.Tensor) -> torch.Tensor:
        """1 for blocks whose norm exceeds the threshold, with the STE gradient."""
        return Step.apply(
            self.block_norms(hidden_pre),
            self.threshold.to(hidden_pre.dtype),
            self.bandwidth,
            self.cfg.jumprelu_ste_to_input,
        )

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        W_dec_norm = self.W_dec_block_norms()
        mode = self.cfg.jumprelu_sparsity_loss_mode
        if mode in ("step", "quadratic"):
            l0 = self._block_step(hidden_pre).sum(dim=-1)
            if mode == "quadratic":
                target_l0 = self.cfg.target_l0
                if target_l0 is None:
                    raise ValueError(
                        "cfg.target_l0 must be set for quadratic sparsity loss mode."
                    )
                per_item_l0_loss = 2 / target_l0 * (l0 - target_l0) ** 2
            else:
                per_item_l0_loss = l0
        elif mode == "tanh":
            per_item_l0_loss = torch.tanh(
                self.cfg.jumprelu_tanh_scale
                * self.block_norms(feature_acts)
                * W_dec_norm
            ).sum(dim=-1)
        else:
            raise ValueError(f"Invalid sparsity loss mode: {mode}")
        losses = {"l0_loss": (step_input.coefficients["l0"] * per_item_l0_loss).mean()}

        if self.cfg.pre_act_loss_coefficient is not None:
            dead_neuron_mask = step_input.dead_neuron_mask
            losses["pre_act_loss"] = calculate_pre_act_loss(
                self.cfg.pre_act_loss_coefficient,
                self.threshold.to(hidden_pre.dtype),
                self.block_norms(hidden_pre),
                None
                if dead_neuron_mask is None
                else self.get_dead_block_mask(dead_neuron_mask),
                W_dec_norm,
            )
        return losses

    @override
    def get_coefficients(self) -> dict[str, float | TrainCoefficientConfig]:
        return {
            "l0": TrainCoefficientConfig(
                value=self.cfg.l0_coefficient,
                warm_up_steps=self.cfg.l0_warm_up_steps,
            ),
        }

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        _fold_W_dec_norm_jumprelu_bsf(self)


def _fold_W_dec_norm_jumprelu_bsf(bsf: JumpReLUBSF | JumpReLUTrainingBSF) -> None:
    # Folding scales each block's pre-activations, and so its norm, by the block's
    # decoder norm, so scale the block's threshold by the same factor.
    block_norms = bsf.W_dec_block_norms().clamp(min=1e-8)
    bsf.fold_and_get_W_dec_norm()
    bsf.threshold.data = bsf.threshold.data * block_norms.to(bsf.threshold.dtype)
