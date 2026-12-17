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

from sae_lens.saes.sae import SAE, SAEConfig, TrainingSAE, TrainingSAEConfig


@dataclass
class BSFConfig(SAEConfig, ABC):
    """Base configuration for block-sparse featurizers (BSFs)."""


@dataclass
class TrainingBSFConfig(TrainingSAEConfig, BSFConfig, ABC):
    """Base configuration for training block-sparse featurizers (BSFs)."""


T_BSF_CONFIG = TypeVar("T_BSF_CONFIG", bound=BSFConfig)
T_TRAINING_BSF_CONFIG = TypeVar("T_TRAINING_BSF_CONFIG", bound=TrainingBSFConfig)


class BSF(SAE[T_BSF_CONFIG], ABC):
    """
    Abstract base class for block-sparse featurizers (BSFs).

    Subclasses define how latents are grouped into blocks by implementing
    latent_block_ids.
    """

    @property
    @abstractmethod
    def latent_block_ids(self) -> torch.Tensor:
        """The block id (from 0 to n_blocks - 1) of each latent, shape (d_sae,)."""


class TrainingBSF(TrainingSAE[T_TRAINING_BSF_CONFIG], BSF[T_TRAINING_BSF_CONFIG], ABC):
    """Abstract base class for training block-sparse featurizers (BSFs)."""
