"""JumpReLU block-sparse featurizers: a block is active when its norm exceeds its threshold.

Training learns a threshold per block with a straight-through estimator, like a
JumpReLU SAE, and penalizes the number of active blocks.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from typing_extensions import override

from sae_lens.saes.bsf import BSF, BSFConfig, TrainingBSF, TrainingBSFConfig
from sae_lens.saes.jumprelu_sae import rectangle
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
        block_size (int): Number of latents per block. Latent i is in block
            i // block_size, so d_sae must be a multiple of block_size.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents, a multiple of block_size.
            Inherited from SAEConfig.
    """

    block_size: int = 4

    @override
    def __post_init__(self):
        super().__post_init__()
        _validate_block_size(self.d_sae, self.block_size)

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
            torch.zeros(
                self.cfg.d_sae // self.cfg.block_size,
                dtype=self.dtype,
                device=self.device,
            )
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
    @torch.no_grad()
    def get_W_dec_norm(self) -> torch.Tensor:
        """The decoder norm of each latent's block, shape (d_sae,)."""
        block_norms = _W_dec_block_norms(self)
        return block_norms.repeat_interleave(self.cfg.block_size).clamp(min=1e-8)

    @override
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)
        blocks = hidden_pre.unflatten(-1, (-1, self.cfg.block_size))
        block_mask = (blocks.norm(dim=-1) > self.threshold).to(hidden_pre.dtype)
        return self.hook_sae_acts_post((blocks * block_mask.unsqueeze(-1)).flatten(-2))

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
        jumprelu_init_l0 (float): Average number of active blocks per sample that the
            thresholds start at. On the first training batch, every block's threshold
            is set to the block norm that gives this L0, measured on the samples whose
            input norm is at most twice the batch median. Set it near the L0 that
            l0_coefficient gives.
        jumprelu_kernel ("gaussian" | "rectangle"): Kernel of the straight-through
            estimator, which replaces the derivative of the step function in the
            backward pass. With bandwidth b, "gaussian" is the normal density with
            mean 0 and standard deviation b / 2, and "rectangle" is 1 / b on
            |x| < b / 2, as in JumpReLUTrainingSAE. Both have total area 1. The
            public block-sparse-featurizer code divides the same Gaussian by
            b * sqrt(2 * pi) rather than (b / 2) * sqrt(2 * pi), which gives it
            total area 1/2 and straight-through gradients half as large as here.
        jumprelu_bandwidth (float): Bandwidth of the straight-through estimator. With
            jumprelu_bandwidth_scale_by_std (the default) this is a multiple of the
            running standard deviation of the block norms, so its scale differs from
            the jumprelu_bandwidth of JumpReLUTrainingSAE. Otherwise it is an absolute
            width in units of block norm, as in JumpReLUTrainingSAE.
        jumprelu_bandwidth_scale_by_std (bool): Whether to multiply jumprelu_bandwidth
            by the running standard deviation (not the variance) of the block norms
            over all blocks and samples: an exponential moving average with decay
            0.99, starting from the first training batch. Block norms grow as training
            scales up the encoder, and a fixed bandwidth then becomes too narrow.
        l0_coefficient (float): Coefficient for the sparsity loss, which penalizes the
            number of active blocks.
        l0_warm_up_steps (int): Number of warm-up steps for the sparsity loss.
        jumprelu_ste_to_input (bool): Whether the straight-through estimator also
            passes gradient to the block norms, and so to the encoder, rather than
            to the thresholds alone.
        block_size (int): Number of latents per block. Latent i is in block
            i // block_size, so d_sae must be a multiple of block_size.
        decoder_init_norm (float | None): Norm to initialize each decoder row to.
            Use None to disable. Defaults to 1.0 here rather than the 0.1 of other
            SAEs: starting at 0.1, most blocks die in the first few thousand steps.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents, a multiple of block_size.
            Inherited from SAEConfig.
    """

    decoder_init_norm: float | None = 1.0
    jumprelu_init_l0: float = 32.0
    jumprelu_kernel: Literal["gaussian", "rectangle"] = "gaussian"
    jumprelu_bandwidth: float = 1.0
    jumprelu_bandwidth_scale_by_std: bool = True
    l0_coefficient: float = 1.0
    l0_warm_up_steps: int = 0
    jumprelu_ste_to_input: bool = True
    block_size: int = 4

    @override
    def __post_init__(self):
        super().__post_init__()
        _validate_block_size(self.d_sae, self.block_size)
        if self.jumprelu_kernel not in ("gaussian", "rectangle"):
            raise ValueError(
                f"jumprelu_kernel must be 'gaussian' or 'rectangle', got "
                f"{self.jumprelu_kernel!r}"
            )

    @override
    @classmethod
    def architecture(cls) -> str:
        return "jumprelu_bsf"


class JumpReLUTrainingBSF(TrainingBSF[JumpReLUTrainingBSFConfig]):
    """
    JumpReLU block-sparse featurizer with training functionality.

    Each block has a learnable threshold on the L2 norm of its pre-activations,
    trained with a straight-through estimator, as for JumpReLU SAEs. Like
    JumpReLUTrainingSAE, the threshold is parameterized directly and projected to be
    non-negative.

    The thresholds start from the first training batch (see jumprelu_init_l0). A
    constant initial threshold fails when a few samples have much larger norms than
    the rest, as the outlier tokens of many LLMs do: their blocks then set the
    threshold, and most other samples activate no block at all. By default the
    estimator uses a Gaussian kernel whose bandwidth follows the running standard
    deviation of the block norms, which grows as training scales up the encoder (see
    jumprelu_kernel and jumprelu_bandwidth_scale_by_std).
    """

    b_enc: nn.Parameter
    threshold: nn.Parameter
    block_norm_std: torch.Tensor

    def __init__(self, cfg: JumpReLUTrainingBSFConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        # Kept in float32 whatever the BSF dtype, see JumpReLUTrainingSAE
        self.threshold = nn.Parameter(
            torch.zeros(
                cfg.d_sae // cfg.block_size, dtype=torch.float32, device=self.device
            )
        )
        # 0 until the first training batch sets the thresholds
        self.register_buffer(
            "block_norm_std",
            torch.tensor(0.0, dtype=torch.float32, device=self.device),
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
    @torch.no_grad()
    def get_W_dec_norm(self) -> torch.Tensor:
        """The decoder norm of each latent's block, shape (d_sae,)."""
        block_norms = _W_dec_block_norms(self)
        return block_norms.repeat_interleave(self.cfg.block_size).clamp(min=1e-8)

    @override
    def _apply(self, *args: Any, **kwargs: Any) -> "JumpReLUTrainingBSF":
        out = super()._apply(*args, **kwargs)
        # nn.Module.to() casts every float parameter and buffer, so restore float32
        threshold = self._parameters.get("threshold")
        if threshold is not None and threshold.dtype != torch.float32:
            threshold.data = threshold.data.float()
        block_norm_std = self._buffers.get("block_norm_std")
        if block_norm_std is not None and block_norm_std.dtype != torch.float32:
            self._buffers["block_norm_std"] = block_norm_std.float()
        return out

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        with torch.no_grad():
            if self.block_norm_std == 0:
                self._init_threshold(step_input.sae_in)
            # Keep the threshold non-negative, see JumpReLUTrainingSAE
            self.threshold.data.clamp_(min=0.0)
        output = super().training_forward_pass(step_input)
        with torch.no_grad():
            std = self._block_norms(output.hidden_pre).float().std()
            self.block_norm_std.mul_(0.99).add_(0.01 * std)
        return output

    @torch.no_grad()
    def _init_threshold(self, sae_in: torch.Tensor) -> None:
        """Set every threshold so that jumprelu_init_l0 blocks are active per sample
        on average, over the samples whose norm is at most twice the batch median."""
        _, hidden_pre = self.encode_with_hidden_pre(sae_in)
        block_norms = self._block_norms(hidden_pre).float()
        sample_norms = sae_in.float().norm(dim=-1)
        typical = block_norms[sample_norms <= 2 * sample_norms.median()].flatten()
        n_active = round(
            self.cfg.jumprelu_init_l0 * typical.numel() / block_norms.shape[-1]
        )
        k = min(max(typical.numel() - n_active, 1), typical.numel())
        self.threshold.data.fill_(typical.kthvalue(k).values.item())
        self.block_norm_std.fill_(block_norms.std())

    def _block_norms(self, hidden_pre: torch.Tensor) -> torch.Tensor:
        return hidden_pre.unflatten(-1, (-1, self.cfg.block_size)).norm(dim=-1)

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
        blocks = hidden_pre.unflatten(-1, (-1, self.cfg.block_size))
        block_mask = self._block_step(blocks.norm(dim=-1))
        feature_acts = self.hook_sae_acts_post(
            (blocks * block_mask.unsqueeze(-1)).flatten(-2)
        )
        return feature_acts, hidden_pre

    def _block_step(self, block_norms: torch.Tensor) -> torch.Tensor:
        """1 for blocks whose norm exceeds the threshold, with the STE gradient."""
        bandwidth = torch.tensor(
            self.cfg.jumprelu_bandwidth, dtype=torch.float32, device=block_norms.device
        )
        if self.cfg.jumprelu_bandwidth_scale_by_std:
            bandwidth = bandwidth * self.block_norm_std
        return BlockStep.apply(
            block_norms,
            self.threshold.to(block_norms.dtype),
            bandwidth.to(block_norms.dtype),
            self.cfg.jumprelu_kernel,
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
        l0 = self._block_step(self._block_norms(hidden_pre)).sum(dim=-1)
        return {"l0_loss": (step_input.coefficients["l0"] * l0).mean()}

    @override
    def process_state_dict_for_saving_inference(
        self, state_dict: dict[str, Any]
    ) -> None:
        super().process_state_dict_for_saving_inference(state_dict)
        del state_dict["block_norm_std"]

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


def _ste_kernel(x: torch.Tensor, bandwidth: torch.Tensor, kernel: str) -> torch.Tensor:
    """The straight-through estimator kernel, see JumpReLUTrainingBSFConfig."""
    if kernel == "rectangle":
        return rectangle(x / bandwidth) / bandwidth
    std = bandwidth / 2
    return torch.exp(-0.5 * (x / std) ** 2) / (std * math.sqrt(2 * math.pi))


class BlockStep(torch.autograd.Function):
    """
    Step function 1[x > threshold] with a straight-through estimator: the backward
    pass uses a kernel of width bandwidth ("gaussian" or "rectangle") in place of the
    step function's derivative.
    """

    @staticmethod
    def forward(
        x: torch.Tensor,
        threshold: torch.Tensor,
        bandwidth: torch.Tensor,  # noqa: ARG004
        kernel: str,  # noqa: ARG004
        ste_to_input: bool,  # noqa: ARG004
    ) -> torch.Tensor:
        return (x > threshold).to(x)

    @staticmethod
    def setup_context(
        ctx: Any,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, bool],
        output: torch.Tensor,
    ) -> None:
        x, threshold, bandwidth, kernel, ste_to_input = inputs
        del output
        ctx.save_for_backward(x, threshold, bandwidth)
        ctx.kernel = kernel
        ctx.ste_to_input = ste_to_input

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor, None, None, None]:
        x, threshold, bandwidth = ctx.saved_tensors
        ste = _ste_kernel(x - threshold, bandwidth, ctx.kernel) * grad_output
        # the step depends on x only through (x - threshold), see Step
        x_grad = ste if ctx.ste_to_input else None
        return x_grad, torch.sum(-ste, dim=0), None, None, None


def _fold_W_dec_norm_jumprelu_bsf(bsf: JumpReLUBSF | JumpReLUTrainingBSF) -> None:
    # Folding scales each block's pre-activations, and so its norm, by the block's
    # decoder norm, so scale the block's threshold by the same factor.
    block_norms = _W_dec_block_norms(bsf).clamp(min=1e-8)
    bsf.fold_and_get_W_dec_norm()
    bsf.threshold.data = bsf.threshold.data * block_norms.to(bsf.threshold.dtype)


def _validate_block_size(d_sae: int, block_size: int) -> None:
    if block_size < 1 or d_sae % block_size != 0:
        raise ValueError(
            f"d_sae ({d_sae}) must be a positive multiple of block_size ({block_size})"
        )


def _W_dec_block_norms(bsf: JumpReLUBSF | JumpReLUTrainingBSF) -> torch.Tensor:
    """Frobenius norm of each block of decoder rows, shape (n_blocks,)."""
    return bsf.W_dec.unflatten(0, (-1, bsf.cfg.block_size)).norm(dim=(1, 2))
