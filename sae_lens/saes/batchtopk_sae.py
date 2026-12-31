from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
from typing_extensions import Self, override

from sae_lens.saes.jumprelu_sae import JumpReLUSAEConfig
from sae_lens.saes.sae import SAEConfig, TrainStepInput, TrainStepOutput
from sae_lens.saes.topk_sae import TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.util import device_supports_float64


def _threshold_dtype(device: torch.device) -> torch.dtype:
    # use double precision as otherwise we can run into numerical issues,
    # unless the device has no float64 (e.g. MPS)
    return torch.double if device_supports_float64(device.type) else torch.float32


class BatchTopK(nn.Module):
    """BatchTopK activation function"""

    def __init__(
        self,
        k: float,
    ):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acts = x.relu()
        flat_acts = acts.flatten()
        # Calculate total number of samples across all non-feature dimensions
        num_samples = acts.shape[:-1].numel()
        acts_topk_flat = torch.topk(flat_acts, round(self.k * num_samples), dim=-1)
        return (
            torch.zeros_like(flat_acts)
            .scatter(-1, acts_topk_flat.indices, acts_topk_flat.values)
            .reshape(acts.shape)
        )


@dataclass
class BatchTopKTrainingSAEConfig(TopKTrainingSAEConfig):
    """
    Configuration class for training a BatchTopKTrainingSAE.

    BatchTopK SAEs maintain k active features on average across the entire batch,
    rather than enforcing k features per sample like standard TopK SAEs. During training,
    the SAE learns a global threshold that is updated based on the minimum positive
    activation value. After training, BatchTopK SAEs are saved as JumpReLU SAEs.

    Args:
        k (float): Average number of features to keep active across the batch. Unlike
            standard TopK SAEs where k is an integer per sample, this is a float
            representing the average number of active features across all samples in
            the batch.
        topk_threshold_lr (float): Learning rate for updating the global topk threshold.
            The threshold is updated using an exponential moving average of the minimum
            positive activation value.
        use_per_latent_aux_loss (bool): Whether each dead latent only reconstructs the
            error on the samples in the batch it's most active on, keeping as many samples
            as an average latent fires on. By default, up to d_in / 2 dead latents
            reconstruct the error of every sample, so dead latents are trained to be dense.
        aux_loss_coefficient (float): Coefficient for the auxiliary loss that encourages
            dead neurons to learn useful features. Inherited from TopKTrainingSAEConfig.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if it was already normalized.
            Inherited from TopKTrainingSAEConfig.
        decoder_init_norm (float | None): Norm to initialize decoder weights to.
            Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): SAE latent dimension (number of features in the SAE).
            Inherited from SAEConfig.
        dtype (str): Data type for the SAE parameters. Inherited from SAEConfig.
        device (str): Device to place the SAE on. Inherited from SAEConfig.
    """

    k: float = 100  # type: ignore[assignment]
    topk_threshold_lr: float = 0.01
    use_per_latent_aux_loss: bool = False

    @override
    @classmethod
    def architecture(cls) -> str:
        return "batchtopk"

    @override
    def get_inference_config_class(self) -> type[SAEConfig]:
        return JumpReLUSAEConfig


class BatchTopKTrainingSAE(TopKTrainingSAE):
    """
    Global Batch TopK Training SAE

    This SAE will maintain the k on average across the batch, rather than enforcing the k per-sample as in standard TopK.

    BatchTopK SAEs are saved as JumpReLU SAEs after training.
    """

    topk_threshold: torch.Tensor
    cfg: BatchTopKTrainingSAEConfig  # type: ignore[assignment]

    def __init__(self, cfg: BatchTopKTrainingSAEConfig, use_error_term: bool = False):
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
        # Loading casts every tensor to the SAE's dtype, threshold included. In e.g.
        # bfloat16 the threshold's small moving-average updates round away to nothing.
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
    def get_activation_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return BatchTopK(self.cfg.k)

    @override
    def calculate_aux_acts(
        self,
        k_aux: int,
        hidden_pre: torch.Tensor,
        dead_neuron_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.cfg.use_per_latent_aux_loss:
            return super().calculate_aux_acts(k_aux, hidden_pre, dead_neuron_mask)

        dead_acts = hidden_pre[..., dead_neuron_mask].relu()
        flat_acts = dead_acts.flatten(end_dim=-2)
        # the number of samples an average latent fires on in a batch
        num_samples = max(1, round(self.cfg.k / self.cfg.d_sae * len(flat_acts)))
        topk = flat_acts.topk(num_samples, dim=0, sorted=False)
        flat_acts = torch.zeros_like(flat_acts).scatter(0, topk.indices, topk.values)
        aux_acts = torch.zeros_like(hidden_pre)
        aux_acts[..., dead_neuron_mask] = flat_acts.view_as(dead_acts)
        return aux_acts

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        output = super().training_forward_pass(step_input)
        self.update_topk_threshold(output.feature_acts)
        output.metrics["topk_threshold"] = self.topk_threshold
        return output

    @torch.no_grad()
    def update_topk_threshold(self, acts_topk: torch.Tensor) -> None:
        positive_mask = acts_topk > 0
        lr = self.cfg.topk_threshold_lr
        # autocast can cause numerical issues with the threshold update
        with torch.autocast(self.topk_threshold.device.type, enabled=False):
            if positive_mask.any():
                min_positive = (
                    acts_topk[positive_mask].min().to(self.topk_threshold.dtype)
                )
                self.topk_threshold = (1 - lr) * self.topk_threshold + lr * min_positive

    @override
    @torch.no_grad()
    def fold_activation_norm_scaling_factor(self, scaling_factor: float) -> None:
        super().fold_activation_norm_scaling_factor(scaling_factor)
        if self.cfg.rescale_acts_by_decoder_norm:
            # The threshold is in units of hidden_pre * W_dec.norm(), and the fold
            # just divided W_dec by the scaling factor. Without this the saved
            # JumpReLU threshold is off by that factor (#763).
            self.topk_threshold /= scaling_factor

    @override
    def process_state_dict_for_saving_inference(
        self, state_dict: dict[str, Any]
    ) -> None:
        super().process_state_dict_for_saving_inference(state_dict)
        # turn the topk threshold into jumprelu threshold
        topk_threshold = state_dict.pop("topk_threshold").item()
        state_dict["threshold"] = torch.ones_like(self.b_enc) * topk_threshold
