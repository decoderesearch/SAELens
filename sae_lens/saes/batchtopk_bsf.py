"""BatchTopK block-sparse featurizers: keep the k * batch_size largest blocks across a batch."""

from dataclasses import dataclass
from typing import Any

import torch
from typing_extensions import Self, override

from sae_lens.saes.batchtopk_sae import _threshold_dtype
from sae_lens.saes.jumprelu_bsf import JumpReLUBSFConfig
from sae_lens.saes.sae import SAEConfig, TrainStepInput, TrainStepOutput
from sae_lens.saes.topk_bsf import TopKTrainingBSF, TopKTrainingBSFConfig
from sae_lens.util import device_supports_float64


def batch_topk_block_mask(block_norms: torch.Tensor, k: float) -> torch.Tensor:
    """
    Select the round(k * num_samples) largest blocks across all samples.

    Args:
        block_norms: Block norms of shape (..., n_blocks).
        k: Average number of blocks to select per sample.

    Returns:
        A mask of the same shape as block_norms, 1 for selected blocks and 0 elsewhere.
    """
    flat_norms = block_norms.flatten()
    num_samples = block_norms.shape[:-1].numel()
    indices = flat_norms.topk(round(k * num_samples)).indices
    mask = torch.zeros_like(flat_norms).scatter_(-1, indices, 1.0)
    return mask.reshape(block_norms.shape)


@dataclass
class BatchTopKTrainingBSFConfig(TopKTrainingBSFConfig):
    """
    Configuration class for training a BatchTopKTrainingBSF.

    BatchTopK BSFs keep k active blocks on average across the batch, rather than k
    blocks for every sample as TopK BSFs do. During training they track a global
    threshold on the block norm, an exponential moving average of the smallest
    active block norm. After training, BatchTopK BSFs are saved as JumpReLU BSFs with
    that threshold.

    Args:
        k (float): Average number of blocks to keep active per sample.
        topk_threshold_lr (float): Learning rate of the moving average that tracks
            the global threshold.
        aux_loss_coefficient (float): Coefficient for the auxiliary loss for dead
            blocks. Inherited from TopKTrainingBSFConfig.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if every block had
            unit Frobenius norm. Inherited from TopKTrainingBSFConfig.
        block_size (int): Number of latents per block. Inherited from
            TopKTrainingBSFConfig.
        decoder_init_norm (float | None): Norm to initialize each decoder row to.
            Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents, a multiple of block_size.
            Inherited from SAEConfig.
    """

    k: float = 100  # type: ignore[assignment]
    topk_threshold_lr: float = 0.01

    @override
    @classmethod
    def architecture(cls) -> str:
        return "batchtopk_bsf"

    @override
    def get_inference_config_class(self) -> type[SAEConfig]:
        return JumpReLUBSFConfig


class BatchTopKTrainingBSF(TopKTrainingBSF):
    """
    BatchTopK block-sparse featurizer for training.

    Keeps the k * batch_size blocks with the largest norms across the whole batch, so
    k blocks are active per sample on average. BatchTopK BSFs are saved as JumpReLU
    BSFs after training.
    """

    topk_threshold: torch.Tensor
    cfg: BatchTopKTrainingBSFConfig  # type: ignore[assignment]

    def __init__(self, cfg: BatchTopKTrainingBSFConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        self.register_buffer(
            "topk_threshold",
            torch.tensor(
                0.0,
                dtype=_threshold_dtype(self.W_dec.device),
                device=self.W_dec.device,
            ),
        )

    @override
    def process_after_loading(self) -> None:
        # Loading casts the threshold to the BSF's dtype, see BatchTopKTrainingSAE
        self.topk_threshold = self.topk_threshold.to(
            _threshold_dtype(self.topk_threshold.device)
        )

    @override
    def to(self, *args: Any, **kwargs: Any) -> Self:
        # a float64 threshold can't be moved to a device with no float64 (e.g. MPS).
        # _parse_to is what nn.Module.to uses to read its arguments.
        device = torch._C._nn._parse_to(*args, **kwargs)[0]  # type: ignore
        if device is not None and not device_supports_float64(device.type):
            self.topk_threshold = self.topk_threshold.float()
        return super().to(*args, **kwargs)

    @override
    def select_blocks(self, block_norms: torch.Tensor) -> torch.Tensor:
        return batch_topk_block_mask(block_norms, self.cfg.k)

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        output = super().training_forward_pass(step_input)
        block_norms = (
            output.feature_acts.detach()
            .unflatten(-1, (-1, self.cfg.block_size))
            .norm(dim=-1)
        )
        self.update_topk_threshold(block_norms)
        output.metrics["topk_threshold"] = self.topk_threshold
        return output

    @torch.no_grad()
    def update_topk_threshold(self, block_norms: torch.Tensor) -> None:
        """Move the threshold towards the smallest active block norm in the batch."""
        active_mask = block_norms > 0
        lr = self.cfg.topk_threshold_lr
        # autocast can cause numerical issues with the threshold update
        with torch.autocast(self.topk_threshold.device.type, enabled=False):
            if active_mask.any():
                min_active = (
                    block_norms[active_mask].min().to(self.topk_threshold.dtype)
                )
                self.topk_threshold = (1 - lr) * self.topk_threshold + lr * min_active

    @override
    @torch.no_grad()
    def fold_activation_norm_scaling_factor(self, scaling_factor: float) -> None:
        super().fold_activation_norm_scaling_factor(scaling_factor)
        if self.cfg.rescale_acts_by_decoder_norm:
            # The threshold is in units of block norms of hidden_pre times the block
            # decoder norms, and the fold just divided W_dec by the scaling factor.
            self.topk_threshold /= scaling_factor

    @override
    def process_state_dict_for_saving_inference(
        self, state_dict: dict[str, Any]
    ) -> None:
        super().process_state_dict_for_saving_inference(state_dict)
        # turn the topk threshold into a JumpReLU threshold for every block
        topk_threshold = state_dict.pop("topk_threshold").item()
        n_blocks = self.cfg.d_sae // self.cfg.block_size
        state_dict["threshold"] = self.b_enc.new_full((n_blocks,), topk_threshold)
