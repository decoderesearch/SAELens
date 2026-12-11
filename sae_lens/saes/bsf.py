"""Base classes for block-sparse featurizers (BSFs).

A BSF partitions its d_sae latents into blocks and chooses sparsity per block, from
the L2 norm of each block's pre-activations. Every latent in an active block keeps
its signed pre-activation (there is no ReLU), and every latent in an inactive block
is zero. Codes keep the flat (..., d_sae) shape of SAE feature activations, so BSFs
work with the rest of SAELens like any other SAE.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

import torch
from typing_extensions import override

from sae_lens.saes.sae import SAE, SAEConfig, TrainingSAE, TrainingSAEConfig


@dataclass
class BSFConfig(SAEConfig, ABC):
    """
    Base configuration for block-sparse featurizers (BSFs).

    Args:
        block_size (int): Number of latents per block. The d_sae latents are split
            into n_blocks = d_sae // block_size contiguous blocks, so latent i is in
            block i // block_size. d_sae must be a multiple of block_size.
    """

    block_size: int = 4

    @property
    def n_blocks(self) -> int:
        return self.d_sae // self.block_size

    @override
    def __post_init__(self):
        super().__post_init__()
        if self.block_size < 1 or self.d_sae % self.block_size != 0:
            raise ValueError(
                f"d_sae ({self.d_sae}) must be a positive multiple of block_size ({self.block_size})"
            )


@dataclass
class TrainingBSFConfig(TrainingSAEConfig, BSFConfig, ABC):
    """
    Base configuration for training block-sparse featurizers (BSFs). See BSFConfig
    for block_size.
    """


T_BSF_CONFIG = TypeVar("T_BSF_CONFIG", bound=BSFConfig)
T_TRAINING_BSF_CONFIG = TypeVar("T_TRAINING_BSF_CONFIG", bound=TrainingBSFConfig)


class BSF(SAE[T_BSF_CONFIG], ABC):
    """
    Abstract base class for block-sparse featurizers (BSFs).

    Subclasses define the block partition by implementing latent_block_ids. Decoder
    norms are per block: get_W_dec_norm() gives each latent the Frobenius norm of its
    block's decoder rows, so fold_W_dec_norm() rescales whole blocks. Rescaling single
    latents would change the relative norms inside a block, and so which blocks fire.
    """

    @property
    @abstractmethod
    def latent_block_ids(self) -> torch.Tensor:
        """The block (from 0 to n_blocks - 1) of every latent, shape (d_sae,)."""

    def sum_over_blocks(self, values: torch.Tensor) -> torch.Tensor:
        """Sum per-latent values within each block: (..., d_sae) -> (..., n_blocks)."""
        out = values.new_zeros(*values.shape[:-1], self.cfg.n_blocks)
        return out.index_add(-1, self.latent_block_ids, values)

    def expand_blocks(self, block_values: torch.Tensor) -> torch.Tensor:
        """Give each latent its block's value: (..., n_blocks) -> (..., d_sae)."""
        return block_values[..., self.latent_block_ids]

    def block_norms(self, acts: torch.Tensor) -> torch.Tensor:
        """L2 norm of each block of a code: (..., d_sae) -> (..., n_blocks)."""
        return _sqrt_with_zero_grad_at_zero(self.sum_over_blocks(acts.pow(2)))

    def W_dec_block_norms(self) -> torch.Tensor:
        """Frobenius norm of each block's decoder rows, shape (n_blocks,)."""
        return _sqrt_with_zero_grad_at_zero(
            self.sum_over_blocks(self.W_dec.pow(2).sum(dim=-1))
        )

    @override
    @torch.no_grad()
    def get_W_dec_norm(self) -> torch.Tensor:
        """The decoder norm of each latent's block, shape (d_sae,)."""
        return self.expand_blocks(self.W_dec_block_norms()).clamp(min=1e-8)


class TrainingBSF(TrainingSAE[T_TRAINING_BSF_CONFIG], BSF[T_TRAINING_BSF_CONFIG], ABC):
    """Abstract base class for training block-sparse featurizers (BSFs)."""

    def get_dead_block_mask(self, dead_neuron_mask: torch.Tensor) -> torch.Tensor:
        """
        Blocks none of whose latents have fired within the dead feature window, as a
        boolean mask of shape (n_blocks,). Takes the trainer's per-latent dead mask.
        """
        return self.sum_over_blocks((~dead_neuron_mask).float()) == 0


def _sqrt_with_zero_grad_at_zero(x: torch.Tensor) -> torch.Tensor:
    # The gradient of sqrt is infinite at 0. Inactive blocks have zero norm, so use a
    # zero gradient there instead, as torch.norm does.
    nonzero = x > 0
    return torch.where(nonzero, x, 1.0).sqrt() * nonzero
