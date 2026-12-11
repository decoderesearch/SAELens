"""TopK block-sparse featurizers: each sample keeps the k blocks with the largest norms."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from typing_extensions import override

from sae_lens.saes.bsf import BSF, BSFConfig, TrainingBSF, TrainingBSFConfig
from sae_lens.saes.sae import TrainCoefficientConfig, TrainStepInput


def topk_block_mask(block_norms: torch.Tensor, k: int) -> torch.Tensor:
    """
    Select the k largest blocks of each sample.

    Args:
        block_norms: Block norms of shape (..., n_blocks).
        k: Number of blocks to select per sample.

    Returns:
        A mask of the same shape as block_norms, 1 for selected blocks and 0 elsewhere.
    """
    indices = block_norms.topk(k, dim=-1, sorted=False).indices
    return torch.zeros_like(block_norms).scatter_(-1, indices, 1.0)


@dataclass
class TopKBSFConfig(BSFConfig):
    """
    Configuration class for TopKBSF inference.

    Args:
        k (int): Number of blocks to keep active per sample. The k blocks whose
            pre-activations have the largest L2 norms stay active, with signed values.
        rescale_acts_by_decoder_norm (bool): Whether to treat the decoder as if every
            block had unit Frobenius norm. This rescales each block's pre-activations
            by its decoder norm before selecting blocks. Requires that the BSF was
            trained this way.
        block_size (int): Number of latents per block. Inherited from BSFConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents (n_blocks * block_size).
            Inherited from SAEConfig.
    """

    k: int = 100
    rescale_acts_by_decoder_norm: bool = False

    @override
    @classmethod
    def architecture(cls) -> str:
        return "topk_bsf"


def _acts_times_W_dec(
    sae: "TopKBSF | TopKTrainingBSF", feature_acts: torch.Tensor
) -> torch.Tensor:
    """Multiply codes by the decoder, optionally normalizing each decoder block to unit norm."""
    W_dec = sae.W_dec
    if sae.cfg.rescale_acts_by_decoder_norm:
        norms = sae.expand_blocks(sae.W_dec_block_norms()).unsqueeze(-1)
        W_dec = W_dec / torch.where(norms == 0, torch.ones_like(norms), norms)
    return feature_acts @ W_dec


def _decode(
    sae: "TopKBSF | TopKTrainingBSF", feature_acts: torch.Tensor
) -> torch.Tensor:
    sae_out_pre = _acts_times_W_dec(sae, feature_acts) + sae.b_dec
    sae_out_pre = sae.hook_sae_recons(sae_out_pre)
    sae_out_pre = sae.run_time_activation_norm_fn_out(sae_out_pre)
    return sae.reshape_fn_out(sae_out_pre, sae.d_head)


def _hidden_pre(sae: "TopKBSF | TopKTrainingBSF", x: torch.Tensor) -> torch.Tensor:
    """Pre-activations, rescaled by the block decoder norms if configured."""
    sae_in = sae.process_sae_in(x)
    hidden_pre = sae.hook_sae_acts_pre(sae_in @ sae.W_enc + sae.b_enc)
    if sae.cfg.rescale_acts_by_decoder_norm:
        hidden_pre = hidden_pre * sae.expand_blocks(sae.W_dec_block_norms())
    return hidden_pre


class TopKBSF(BSF[TopKBSFConfig]):
    """
    An inference-only block-sparse featurizer that keeps, for each sample, the k
    blocks whose pre-activations have the largest L2 norms. Latents in the kept
    blocks keep their signed pre-activations, and all other latents are zero.
    """

    b_enc: nn.Parameter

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
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden_pre = _hidden_pre(self, x)
        block_mask = topk_block_mask(self.block_norms(hidden_pre), self.cfg.k)
        return self.hook_sae_acts_post(hidden_pre * self.expand_blocks(block_mask))

    @override
    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        return _decode(self, feature_acts)

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        if not self.cfg.rescale_acts_by_decoder_norm:
            raise NotImplementedError(
                "Folding W_dec_norm is not safe for TopKBSFs when rescale_acts_by_decoder_norm is False, as this may change which blocks are selected"
            )
        super().fold_W_dec_norm()

    @override
    @torch.no_grad()
    def fold_activation_whitening(
        self,
        mean: torch.Tensor,
        whitening_matrix: torch.Tensor,
        unwhitening_matrix: torch.Tensor,
    ) -> None:
        if self.cfg.rescale_acts_by_decoder_norm:
            # Unwhitening changes the decoder block norms, which would change the
            # block selection. Folding the norms first makes the selection
            # independent of them, so the whitening can then be folded exactly.
            self.fold_W_dec_norm()
            self.cfg.rescale_acts_by_decoder_norm = False
        super().fold_activation_whitening(mean, whitening_matrix, unwhitening_matrix)


@dataclass
class TopKTrainingBSFConfig(TrainingBSFConfig):
    """
    Configuration class for training a TopKTrainingBSF.

    Args:
        k (int): Number of blocks to keep active per sample, chosen by the L2 norm of
            each block's pre-activations.
        aux_loss_coefficient (float): Coefficient for the auxiliary loss that has dead
            blocks reconstruct the residual error of the live blocks, which helps
            prevent blocks from dying.
        rescale_acts_by_decoder_norm (bool): Treat the decoder as if every block had
            unit Frobenius norm. This is a good idea since decoder norms can drift
            during training, and this affects which blocks are selected.
        block_size (int): Number of latents per block. Inherited from BSFConfig.
        decoder_init_norm (float | None): Norm to initialize each decoder row to.
            Use None to disable. Inherited from TrainingSAEConfig.
        d_in (int): Input dimension (dimensionality of the activations being encoded).
            Inherited from SAEConfig.
        d_sae (int): Total number of latents (n_blocks * block_size).
            Inherited from SAEConfig.
    """

    k: int = 100
    aux_loss_coefficient: float = 1.0
    rescale_acts_by_decoder_norm: bool = True

    @override
    def __post_init__(self):
        # These modes normalize each input by its own norm or mean and std, which the
        # auxiliary loss can't account for: its reconstruction is in normalized space
        # while the residual it reconstructs is in the original space.
        if self.normalize_activations in ("constant_norm_rescale", "layer_norm"):
            raise ValueError(
                f"normalize_activations={self.normalize_activations!r} is not supported "
                f"for training TopK-based BSFs ({type(self).__name__}). Use "
                "'expected_average_only_in' or 'none' instead."
            )
        super().__post_init__()

    @override
    @classmethod
    def architecture(cls) -> str:
        return "topk_bsf"


class TopKTrainingBSF(TrainingBSF[TopKTrainingBSFConfig]):
    """
    TopK block-sparse featurizer with training functionality. Keeps the k largest
    blocks of each sample and adds a block AuxK loss for dead blocks.
    """

    b_enc: nn.Parameter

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

    def select_blocks(self, block_norms: torch.Tensor) -> torch.Tensor:
        """Mask of the active blocks, the same shape as block_norms."""
        return topk_block_mask(block_norms, self.cfg.k)

    @override
    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_pre = _hidden_pre(self, x)
        block_mask = self.select_blocks(self.block_norms(hidden_pre))
        feature_acts = self.hook_sae_acts_post(
            hidden_pre * self.expand_blocks(block_mask)
        )
        return feature_acts, hidden_pre

    @override
    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        return _decode(self, feature_acts)

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        aux_loss = self.calculate_block_aux_loss(
            sae_in=step_input.sae_in,
            sae_out=sae_out,
            hidden_pre=hidden_pre,
            dead_neuron_mask=step_input.dead_neuron_mask,
        )
        return {"auxiliary_reconstruction_loss": aux_loss}

    def calculate_block_aux_loss(
        self,
        sae_in: torch.Tensor,
        sae_out: torch.Tensor,
        hidden_pre: torch.Tensor,
        dead_neuron_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Block version of the TopK auxiliary (AuxK) loss.

        The top k_aux dead blocks of each sample, by block norm, reconstruct the
        residual error of the live blocks. A block is dead if none of its latents
        fired within the dead feature window. k_aux is d_in // 2 latents' worth of
        blocks, the TopK SAE heuristic.
        """
        if dead_neuron_mask is None:
            return sae_out.new_tensor(0.0)
        dead_blocks = self.get_dead_block_mask(dead_neuron_mask)
        # NOTE: checking the number of dead blocks forces a GPU sync
        num_dead = int(dead_blocks.sum())
        if num_dead == 0:
            return sae_out.new_tensor(0.0)

        residual = (sae_in - sae_out).detach()

        k_aux = max(sae_in.shape[-1] // 2 // self.cfg.block_size, 1)
        # Reduce the scale of the loss if there are a small number of dead blocks
        scale = min(num_dead / k_aux, 1.0)
        k_aux = min(k_aux, num_dead)

        dead_block_norms = self.block_norms(hidden_pre.detach()).masked_fill(
            ~dead_blocks, -torch.inf
        )
        aux_block_mask = topk_block_mask(dead_block_norms, k_aux)
        auxk_acts = hidden_pre * self.expand_blocks(aux_block_mask)

        # The reconstruction has no b_dec, since b_dec is already in the residual
        recons = _acts_times_W_dec(self, auxk_acts)
        recons = self.reshape_fn_out(recons, self.d_head)
        auxk_loss = (recons - residual).pow(2).sum(dim=-1).mean()
        return self.cfg.aux_loss_coefficient * scale * auxk_loss

    @override
    @torch.no_grad()
    def fold_W_dec_norm(self) -> None:
        if not self.cfg.rescale_acts_by_decoder_norm:
            raise NotImplementedError(
                "Folding W_dec_norm is not safe for TopKBSFs when rescale_acts_by_decoder_norm is False, as this may change which blocks are selected"
            )
        super().fold_W_dec_norm()

    @override
    @torch.no_grad()
    def fold_activation_whitening(
        self,
        mean: torch.Tensor,
        whitening_matrix: torch.Tensor,
        unwhitening_matrix: torch.Tensor,
    ) -> None:
        if self.cfg.rescale_acts_by_decoder_norm:
            # see TopKBSF.fold_activation_whitening
            self.fold_W_dec_norm()
            self.cfg.rescale_acts_by_decoder_norm = False
        super().fold_activation_whitening(mean, whitening_matrix, unwhitening_matrix)

    @override
    def get_coefficients(self) -> dict[str, TrainCoefficientConfig | float]:
        return {}

    @override
    def process_state_dict_for_saving_inference(
        self, state_dict: dict[str, Any]
    ) -> None:
        super().process_state_dict_for_saving_inference(state_dict)
        if self.cfg.rescale_acts_by_decoder_norm:
            # fold the block norms into the saved weights, so they are unit norm
            W_dec_norm = self.get_W_dec_norm()
            state_dict["W_enc"] = state_dict["W_enc"] * W_dec_norm
            state_dict["b_enc"] = state_dict["b_enc"] * W_dec_norm
            state_dict["W_dec"] = state_dict["W_dec"] / W_dec_norm.unsqueeze(1)
