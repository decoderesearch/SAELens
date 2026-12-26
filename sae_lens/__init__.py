# ruff: noqa: E402
__version__ = "6.59.1"

import logging
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

from sae_lens.saes import (
    BSF,
    SAE,
    AbsTopKSAE,
    AbsTopKSAEConfig,
    AbsTopKTrainingSAE,
    AbsTopKTrainingSAEConfig,
    BatchTopKTrainingBSF,
    BatchTopKTrainingBSFConfig,
    BatchTopKTrainingSAE,
    BatchTopKTrainingSAEConfig,
    BeFONDSAE,
    BeFONDSAEConfig,
    BSFConfig,
    GatedSAE,
    GatedSAEConfig,
    GatedTrainingSAE,
    GatedTrainingSAEConfig,
    JumpReLUBSF,
    JumpReLUBSFConfig,
    JumpReLUSAE,
    JumpReLUSAEConfig,
    JumpReLUSkipTranscoder,
    JumpReLUSkipTranscoderConfig,
    JumpReLUTrainingBSF,
    JumpReLUTrainingBSFConfig,
    JumpReLUTrainingSAE,
    JumpReLUTrainingSAEConfig,
    JumpReLUTranscoder,
    JumpReLUTranscoderConfig,
    MatchingPursuitSAE,
    MatchingPursuitSAEConfig,
    MatchingPursuitTrainingSAE,
    MatchingPursuitTrainingSAEConfig,
    MatryoshkaBatchTopKTrainingSAE,
    MatryoshkaBatchTopKTrainingSAEConfig,
    SAEConfig,
    SkipTranscoder,
    SkipTranscoderConfig,
    StandardSAE,
    StandardSAEConfig,
    StandardTrainingSAE,
    StandardTrainingSAEConfig,
    TemporalSAE,
    TemporalSAEConfig,
    TopKBSF,
    TopKBSFConfig,
    TopKSAE,
    TopKSAEConfig,
    TopKSkipTranscoder,
    TopKSkipTranscoderConfig,
    TopKTrainingBSF,
    TopKTrainingBSFConfig,
    TopKTrainingSAE,
    TopKTrainingSAEConfig,
    TopKTranscoder,
    TopKTranscoderConfig,
    TrainingBSF,
    TrainingBSFConfig,
    TrainingSAE,
    TrainingSAEConfig,
    Transcoder,
    TranscoderConfig,
)

from .analysis.compat import has_hooked_transformer
from .analysis.sae_transformer_bridge import SAETransformerBridge
from .cache_activations_runner import CacheActivationsRunner
from .config import (
    CacheActivationsRunnerConfig,
    LanguageModelSAERunnerConfig,
    LoggingConfig,
    PretokenizeRunnerConfig,
)
from .evals import run_evals
from .llm_sae_training_runner import LanguageModelSAETrainingRunner, SAETrainingRunner
from .loading.pretrained_sae_loaders import (
    PretrainedSaeDiskLoader,
    PretrainedSaeHuggingfaceLoader,
)
from .multi_sae_training_runner import (
    MultiSAEEvaluator,
    MultiSAETrainingRunner,
    MultiSAETrainingRunnerConfig,
)
from .pretokenize_runner import PretokenizeRunner, pretokenize_runner
from .registry import register_sae_class, register_sae_training_class
from .training.activations_store import ActivationsStore
from .training.sae_trainer import SAETrainer
from .training.upload_saes_to_huggingface import upload_saes_to_huggingface

__all__ = [
    "SAE",
    "SAEConfig",
    "TrainingSAE",
    "TrainingSAEConfig",
    "ActivationsStore",
    "LanguageModelSAERunnerConfig",
    "LanguageModelSAETrainingRunner",
    "CacheActivationsRunnerConfig",
    "CacheActivationsRunner",
    "PretokenizeRunnerConfig",
    "PretokenizeRunner",
    "pretokenize_runner",
    "run_evals",
    "upload_saes_to_huggingface",
    "PretrainedSaeHuggingfaceLoader",
    "PretrainedSaeDiskLoader",
    "register_sae_class",
    "register_sae_training_class",
    "StandardSAE",
    "StandardSAEConfig",
    "StandardTrainingSAE",
    "StandardTrainingSAEConfig",
    "GatedSAE",
    "GatedSAEConfig",
    "GatedTrainingSAE",
    "GatedTrainingSAEConfig",
    "TopKSAE",
    "TopKSAEConfig",
    "TopKTrainingSAE",
    "TopKTrainingSAEConfig",
    "JumpReLUSAE",
    "JumpReLUSAEConfig",
    "JumpReLUTrainingSAE",
    "JumpReLUTrainingSAEConfig",
    "SAETrainingRunner",
    "SAETrainer",
    "LoggingConfig",
    "AbsTopKSAE",
    "AbsTopKSAEConfig",
    "AbsTopKTrainingSAE",
    "AbsTopKTrainingSAEConfig",
    "BatchTopKTrainingSAE",
    "BeFONDSAE",
    "BeFONDSAEConfig",
    "BatchTopKTrainingSAEConfig",
    "Transcoder",
    "TranscoderConfig",
    "SkipTranscoder",
    "SkipTranscoderConfig",
    "JumpReLUTranscoder",
    "JumpReLUTranscoderConfig",
    "JumpReLUSkipTranscoder",
    "JumpReLUSkipTranscoderConfig",
    "TopKTranscoder",
    "TopKTranscoderConfig",
    "TopKSkipTranscoder",
    "TopKSkipTranscoderConfig",
    "MatryoshkaBatchTopKTrainingSAE",
    "MatryoshkaBatchTopKTrainingSAEConfig",
    "TemporalSAE",
    "TemporalSAEConfig",
    "MatchingPursuitSAE",
    "MatchingPursuitTrainingSAE",
    "MatchingPursuitSAEConfig",
    "MatchingPursuitTrainingSAEConfig",
    "MultiSAEEvaluator",
    "MultiSAETrainingRunner",
    "MultiSAETrainingRunnerConfig",
    "SAETransformerBridge",
    "BSF",
    "BSFConfig",
    "TrainingBSF",
    "TrainingBSFConfig",
    "TopKBSF",
    "TopKBSFConfig",
    "TopKTrainingBSF",
    "TopKTrainingBSFConfig",
    "BatchTopKTrainingBSF",
    "BatchTopKTrainingBSFConfig",
    "JumpReLUBSF",
    "JumpReLUBSFConfig",
    "JumpReLUTrainingBSF",
    "JumpReLUTrainingBSFConfig",
]

# Conditional export for HookedSAETransformer (HookedTransformer was removed in transformer-lens v4)
if has_hooked_transformer():
    from .analysis.hooked_sae_transformer import HookedSAETransformer  # noqa: F401

    __all__.append("HookedSAETransformer")

# Hidden from type checkers, which would otherwise accept any attribute of sae_lens
if not TYPE_CHECKING:

    def __getattr__(name: str):
        if name == "HookedSAETransformer":
            # ImportError rather than AttributeError, since `from sae_lens import X`
            # replaces an AttributeError's message with a generic one
            raise ImportError(
                "HookedSAETransformer requires transformer-lens<4.0, which removed "
                "HookedTransformer. Use SAETransformerBridge instead, or install "
                "transformer-lens<4.0."
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


register_sae_class("standard", StandardSAE, StandardSAEConfig)
register_sae_training_class("standard", StandardTrainingSAE, StandardTrainingSAEConfig)
register_sae_class("gated", GatedSAE, GatedSAEConfig)
register_sae_training_class("gated", GatedTrainingSAE, GatedTrainingSAEConfig)
register_sae_class("topk", TopKSAE, TopKSAEConfig)
register_sae_training_class("topk", TopKTrainingSAE, TopKTrainingSAEConfig)
register_sae_class("abstopk", AbsTopKSAE, AbsTopKSAEConfig)
register_sae_training_class("abstopk", AbsTopKTrainingSAE, AbsTopKTrainingSAEConfig)
register_sae_class("jumprelu", JumpReLUSAE, JumpReLUSAEConfig)
register_sae_training_class("jumprelu", JumpReLUTrainingSAE, JumpReLUTrainingSAEConfig)
register_sae_training_class(
    "batchtopk", BatchTopKTrainingSAE, BatchTopKTrainingSAEConfig
)
register_sae_training_class(
    "matryoshka_batchtopk",
    MatryoshkaBatchTopKTrainingSAE,
    MatryoshkaBatchTopKTrainingSAEConfig,
)
register_sae_class("transcoder", Transcoder, TranscoderConfig)
register_sae_class("skip_transcoder", SkipTranscoder, SkipTranscoderConfig)
register_sae_class("topk_transcoder", TopKTranscoder, TopKTranscoderConfig)
register_sae_class("topk_skip_transcoder", TopKSkipTranscoder, TopKSkipTranscoderConfig)
register_sae_class("jumprelu_transcoder", JumpReLUTranscoder, JumpReLUTranscoderConfig)
register_sae_class(
    "jumprelu_skip_transcoder", JumpReLUSkipTranscoder, JumpReLUSkipTranscoderConfig
)
register_sae_class("temporal", TemporalSAE, TemporalSAEConfig)
register_sae_class("befond", BeFONDSAE, BeFONDSAEConfig)
register_sae_class("matching_pursuit", MatchingPursuitSAE, MatchingPursuitSAEConfig)
register_sae_training_class(
    "matching_pursuit", MatchingPursuitTrainingSAE, MatchingPursuitTrainingSAEConfig
)
register_sae_class("topk_bsf", TopKBSF, TopKBSFConfig)
register_sae_training_class("topk_bsf", TopKTrainingBSF, TopKTrainingBSFConfig)
register_sae_training_class(
    "batchtopk_bsf", BatchTopKTrainingBSF, BatchTopKTrainingBSFConfig
)
register_sae_class("jumprelu_bsf", JumpReLUBSF, JumpReLUBSFConfig)
register_sae_training_class(
    "jumprelu_bsf", JumpReLUTrainingBSF, JumpReLUTrainingBSFConfig
)
