# ruff: noqa: T201
import argparse
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

import einops
import pandas as pd
import torch
from tqdm.auto import tqdm

from sae_lens import logger
from sae_lens.analysis.compat import default_model_class_name
from sae_lens.load_model import load_model
from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
from sae_lens.saes.sae import SAE
from sae_lens.saes.transcoder import Transcoder
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.transformer_lens_compat import HookedRootModule
from sae_lens.util import (
    extract_stop_at_layer_from_tlens_hook_name,
    get_special_token_ids,
    safe_to,
)


@contextmanager
def _disable_error_term(sae: SAE[Any]):
    """Temporarily disable the SAE's built-in error term during evaluation.

    Directly mutates ``_use_error_term`` (rather than the deprecated property)
    so evaluation measures the SAE's true reconstruction without emitting
    spurious deprecation warnings.
    """
    prev = sae._use_error_term
    sae._use_error_term = False
    try:
        yield
    finally:
        sae._use_error_term = prev


def get_library_version() -> str:
    try:
        return version("sae_lens")
    except PackageNotFoundError:
        return "unknown"


def get_git_hash() -> str:
    """
    Retrieves the current Git commit hash.
    Returns 'unknown' if the hash cannot be determined.
    """
    try:
        # Ensure the command is run in the directory where .git exists
        git_dir = Path(__file__).resolve().parent.parent  # Adjust if necessary
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=git_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


# Everything by default is false so the user can just set the ones they want to true
@dataclass
class EvalConfig:
    batch_size_prompts: int | None = None

    # Reconstruction metrics
    n_eval_reconstruction_batches: int = 10
    compute_kl: bool = False
    compute_ce_loss: bool = False

    # Sparsity and variance metrics
    n_eval_sparsity_variance_batches: int = 1
    compute_l2_norms: bool = False
    compute_sparsity_metrics: bool = False
    compute_variance_metrics: bool = False
    # compute featurewise density statistics
    compute_featurewise_density_statistics: bool = False

    # compute featurewise_weight_based_metrics
    compute_featurewise_weight_based_metrics: bool = False

    library_version: str = field(default_factory=get_library_version)
    git_hash: str = field(default_factory=get_git_hash)


def get_eval_everything_config(
    batch_size_prompts: int | None = None,
    n_eval_reconstruction_batches: int = 10,
    n_eval_sparsity_variance_batches: int = 1,
) -> EvalConfig:
    """
    Returns an EvalConfig object with all metrics set to True, so that when passed to run_evals all available metrics will be run.
    """
    return EvalConfig(
        batch_size_prompts=batch_size_prompts,
        n_eval_reconstruction_batches=n_eval_reconstruction_batches,
        compute_kl=True,
        compute_ce_loss=True,
        compute_l2_norms=True,
        n_eval_sparsity_variance_batches=n_eval_sparsity_variance_batches,
        compute_sparsity_metrics=True,
        compute_variance_metrics=True,
        compute_featurewise_density_statistics=True,
        compute_featurewise_weight_based_metrics=True,
    )


@torch.no_grad()
def run_evals(
    sae: SAE[Any],
    activation_store: ActivationsStore,
    model: HookedRootModule,
    activation_scaler: ActivationScaler,
    eval_config: EvalConfig = EvalConfig(),
    model_kwargs: Mapping[str, Any] = {},
    exclude_special_tokens: Iterable[int] | bool = True,
    verbose: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(sae, Transcoder):
        raise ValueError(
            "run_evals does not support transcoders. It compares the SAE's output "
            "with its input activations and splices it in at its input hook, but a "
            "transcoder predicts the activations at a different hook (hook_name_out)."
        )
    ignore_tokens = None
    if exclude_special_tokens is True:
        ignore_tokens = list(get_special_token_ids(model.tokenizer))  # type: ignore
    elif exclude_special_tokens:
        ignore_tokens = list(exclude_special_tokens)

    hook_name = sae.cfg.metadata.hook_name
    actual_batch_size = (
        eval_config.batch_size_prompts or activation_store.store_batch_size_prompts
    )

    if (
        eval_config.compute_kl or eval_config.compute_ce_loss
    ) and eval_config.n_eval_reconstruction_batches <= 0:
        raise ValueError(
            "eval_config.n_eval_reconstruction_batches must be > 0 when "
            "compute_kl or compute_ce_loss is True."
        )
    compute_sparsity_variance_metrics = (
        eval_config.compute_l2_norms
        or eval_config.compute_sparsity_metrics
        or eval_config.compute_variance_metrics
        or eval_config.compute_featurewise_density_statistics
    )
    if (
        compute_sparsity_variance_metrics
        and eval_config.n_eval_sparsity_variance_batches <= 0
    ):
        raise ValueError(
            "eval_config.n_eval_sparsity_variance_batches must be > 0 when "
            "compute_l2_norms, compute_sparsity_metrics, compute_variance_metrics, "
            "or compute_featurewise_density_statistics is True."
        )

    # TODO: Come up with a cleaner long term strategy here for SAEs that do reshaping.
    # turn off hook_z reshaping mode if it's on, and restore it after evals
    if "hook_z" in hook_name:
        previous_hook_z_reshaping_mode = sae.hook_z_reshaping_mode
        sae.turn_off_forward_pass_hook_z_reshaping()
    else:
        previous_hook_z_reshaping_mode = None

    all_metrics = {
        "model_behavior_preservation": {},
        "model_performance_preservation": {},
        "reconstruction_quality": {},
        "shrinkage": {},
        "sparsity": {},
        "token_stats": {},
    }

    if eval_config.compute_kl or eval_config.compute_ce_loss:
        reconstruction_metrics = get_downstream_reconstruction_metrics(
            sae,
            model,
            activation_store,
            activation_scaler,
            compute_kl=eval_config.compute_kl,
            compute_ce_loss=eval_config.compute_ce_loss,
            n_batches=eval_config.n_eval_reconstruction_batches,
            eval_batch_size_prompts=actual_batch_size,
            ignore_tokens=ignore_tokens,
            verbose=verbose,
            model_kwargs=model_kwargs,
        )

        if eval_config.compute_kl:
            all_metrics["model_behavior_preservation"].update(
                {
                    "kl_div_score": reconstruction_metrics["kl_div_score"],
                    "kl_div_with_ablation": reconstruction_metrics[
                        "kl_div_with_ablation"
                    ],
                    "kl_div_with_sae": reconstruction_metrics["kl_div_with_sae"],
                }
            )

        if eval_config.compute_ce_loss:
            all_metrics["model_performance_preservation"].update(
                {
                    "ce_loss_score": reconstruction_metrics["ce_loss_score"],
                    "ce_loss_with_ablation": reconstruction_metrics[
                        "ce_loss_with_ablation"
                    ],
                    "ce_loss_with_sae": reconstruction_metrics["ce_loss_with_sae"],
                    "ce_loss_without_sae": reconstruction_metrics[
                        "ce_loss_without_sae"
                    ],
                }
            )

    if compute_sparsity_variance_metrics:
        sparsity_variance_metrics, feature_metrics = get_sparsity_and_variance_metrics(
            sae,
            model,
            activation_store,
            activation_scaler,
            compute_l2_norms=eval_config.compute_l2_norms,
            compute_sparsity_metrics=eval_config.compute_sparsity_metrics,
            compute_variance_metrics=eval_config.compute_variance_metrics,
            compute_featurewise_density_statistics=eval_config.compute_featurewise_density_statistics,
            n_batches=eval_config.n_eval_sparsity_variance_batches,
            eval_batch_size_prompts=actual_batch_size,
            model_kwargs=model_kwargs,
            ignore_tokens=ignore_tokens,
            verbose=verbose,
        )

        if eval_config.compute_l2_norms:
            all_metrics["shrinkage"].update(
                {
                    "l2_norm_in": sparsity_variance_metrics["l2_norm_in"],
                    "l2_norm_out": sparsity_variance_metrics["l2_norm_out"],
                    "l2_ratio": sparsity_variance_metrics["l2_ratio"],
                    "relative_reconstruction_bias": sparsity_variance_metrics[
                        "relative_reconstruction_bias"
                    ],
                }
            )

        if eval_config.compute_sparsity_metrics:
            all_metrics["sparsity"].update(
                {
                    "l0": sparsity_variance_metrics["l0"],
                    "l1": sparsity_variance_metrics["l1"],
                }
            )

        if eval_config.compute_variance_metrics:
            all_metrics["reconstruction_quality"].update(
                {
                    "explained_variance": sparsity_variance_metrics[
                        "explained_variance"
                    ],
                    "explained_variance_legacy": sparsity_variance_metrics[
                        "explained_variance_legacy"
                    ],
                    "mse": sparsity_variance_metrics["mse"],
                    "cossim": sparsity_variance_metrics["cossim"],
                }
            )
    else:
        feature_metrics = {}

    if eval_config.compute_featurewise_weight_based_metrics:
        feature_metrics |= get_featurewise_weight_based_metrics(sae)

    if len(all_metrics) == 0:
        raise ValueError(
            "No metrics were computed, please set at least one metric to True."
        )

    # restore previous hook z reshaping mode if necessary
    if "hook_z" in hook_name:
        if previous_hook_z_reshaping_mode and not sae.hook_z_reshaping_mode:
            sae.turn_on_forward_pass_hook_z_reshaping()
        elif not previous_hook_z_reshaping_mode and sae.hook_z_reshaping_mode:
            sae.turn_off_forward_pass_hook_z_reshaping()

    total_tokens_evaluated_eval_reconstruction = (
        activation_store.context_size
        * eval_config.n_eval_reconstruction_batches
        * actual_batch_size
    )

    total_tokens_evaluated_eval_sparsity_variance = (
        activation_store.context_size
        * eval_config.n_eval_sparsity_variance_batches
        * actual_batch_size
    )

    all_metrics["token_stats"] = {
        "total_tokens_eval_reconstruction": total_tokens_evaluated_eval_reconstruction,
        "total_tokens_eval_sparsity_variance": total_tokens_evaluated_eval_sparsity_variance,
    }

    # Remove empty metric groups
    all_metrics = {k: v for k, v in all_metrics.items() if v}

    return all_metrics, feature_metrics


def get_featurewise_weight_based_metrics(sae: SAE[Any]) -> dict[str, Any]:
    encoder_norms = sae.W_enc.norm(dim=-2).cpu().tolist()
    encoder_decoder_cosine_sim = (
        torch.nn.functional.cosine_similarity(sae.W_dec, sae.W_enc.T).cpu().tolist()
    )

    metrics = {
        "encoder_norm": encoder_norms,
        "encoder_decoder_cosine_sim": encoder_decoder_cosine_sim,
    }
    if hasattr(sae, "b_enc") and sae.b_enc is not None:
        metrics["encoder_bias"] = sae.b_enc.cpu().tolist()  # type: ignore
    return metrics


def get_downstream_reconstruction_metrics(
    sae: SAE[Any],
    model: HookedRootModule,
    activation_store: ActivationsStore,
    activation_scaler: ActivationScaler,
    compute_kl: bool,
    compute_ce_loss: bool,
    n_batches: int,
    eval_batch_size_prompts: int,
    ignore_tokens: list[int] | None = None,
    verbose: bool = False,
    model_kwargs: Mapping[str, Any] = {},
):
    metrics_dict = {}
    if compute_kl:
        metrics_dict["kl_div_with_sae"] = []
        metrics_dict["kl_div_with_ablation"] = []
    if compute_ce_loss:
        metrics_dict["ce_loss_with_sae"] = []
        metrics_dict["ce_loss_without_sae"] = []
        metrics_dict["ce_loss_with_ablation"] = []

    batch_iter = range(n_batches)
    if verbose:
        batch_iter = tqdm(batch_iter, desc="Reconstruction Batches", leave=False)

    for _ in batch_iter:
        batch_tokens = activation_store.get_batch_tokens(eval_batch_size_prompts)
        for metric_name, metric_value in get_recons_loss(
            sae,
            model,
            activation_scaler,
            batch_tokens,
            compute_kl=compute_kl,
            compute_ce_loss=compute_ce_loss,
            ignore_tokens=ignore_tokens,
            model_kwargs=model_kwargs,
        ).items():
            if ignore_tokens:
                mask = torch.logical_not(
                    torch.any(
                        torch.stack(
                            [batch_tokens == token for token in ignore_tokens], dim=0
                        ),
                        dim=0,
                    )
                )
                if metric_value.shape[1] != mask.shape[1]:
                    # ce loss will be missing the last value
                    mask = mask[:, :-1]
                metric_value = metric_value[mask]

            metrics_dict[metric_name].append(metric_value)

    metrics: dict[str, float] = {}
    for metric_name, metric_values in metrics_dict.items():
        # Average in float64 on CPU (MPS has no float64): a bfloat16 or float16
        # mean is rounded to that dtype (about 3 significant digits for bfloat16).
        metric_values_64 = safe_to(torch.cat(metric_values), "cpu", torch.float64)
        metrics[f"{metric_name}"] = metric_values_64.mean().item()

    if compute_kl:
        metrics["kl_div_score"] = (
            metrics["kl_div_with_ablation"] - metrics["kl_div_with_sae"]
        ) / metrics["kl_div_with_ablation"]

    if compute_ce_loss:
        metrics["ce_loss_score"] = (
            metrics["ce_loss_with_ablation"] - metrics["ce_loss_with_sae"]
        ) / (metrics["ce_loss_with_ablation"] - metrics["ce_loss_without_sae"])

    return metrics


class ExplainedVarianceCalculator:
    """Streaming calculator for explained variance (R²) over batches.

    Computes 1 - E[||x - x_hat||²] / Var(x), where Var(x) = E[||x||²] - ||E[x]||²
    is the total variance summed over dimensions. Batches may have different
    sizes; every sample is weighted equally.

    Cross-batch sums are accumulated on CPU in float64, since Var(x) is a
    difference of two large nearly-equal numbers when activations have a large
    mean component and is prone to catastrophic cancellation.
    """

    def __init__(self) -> None:
        self.sum_x: torch.Tensor | None = None
        self.sum_squared_norm = 0.0
        self.sum_squared_residual = 0.0
        self.num_samples = 0

    def add_batch(self, sae_output: torch.Tensor, hidden_acts: torch.Tensor) -> None:
        """Add a batch. Both shapes: (batch_size, hidden_dim)."""
        # Promote before squaring or reducing: converting a low-precision sum
        # afterwards cannot recover overflow or variance lost to rounding.
        hidden_acts = hidden_acts.to(
            torch.promote_types(hidden_acts.dtype, torch.float32)
        )
        batch_sum = safe_to(hidden_acts.sum(dim=0), "cpu", torch.float64)
        self.sum_x = batch_sum if self.sum_x is None else self.sum_x + batch_sum
        self.sum_squared_norm += hidden_acts.pow(2).sum().item()
        self.sum_squared_residual += (hidden_acts - sae_output).pow(2).sum().item()
        self.num_samples += hidden_acts.shape[0]

    def compute(self) -> float:
        """Return explained variance (R²) across all samples."""
        if self.num_samples == 0 or self.sum_x is None:
            return 0.0

        # Total variance = E[||x||²] - ||E[x]||²
        mean_squared_norm = self.sum_squared_norm / self.num_samples
        mean_x = self.sum_x / self.num_samples
        total_variance = mean_squared_norm - mean_x.pow(2).sum().item()

        # MSE = E[||x - x_hat||²]
        mse = self.sum_squared_residual / self.num_samples

        if total_variance < 1e-10:
            return 1.0 if mse < 1e-10 else 0.0
        return 1.0 - mse / total_variance


def get_sparsity_and_variance_metrics(
    sae: SAE[Any],
    model: HookedRootModule,
    activation_store: ActivationsStore,
    activation_scaler: ActivationScaler,
    n_batches: int,
    compute_l2_norms: bool,
    compute_sparsity_metrics: bool,
    compute_variance_metrics: bool,
    compute_featurewise_density_statistics: bool,
    eval_batch_size_prompts: int,
    model_kwargs: Mapping[str, Any],
    ignore_tokens: list[int] | None = None,
    verbose: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    hook_name = sae.cfg.metadata.hook_name
    hook_head_index = sae.cfg.metadata.hook_head_index

    metric_dict = {}

    if compute_l2_norms:
        metric_dict["l2_norm_in"] = []
        metric_dict["l2_norm_out"] = []
        metric_dict["l2_ratio"] = []
    if compute_sparsity_metrics:
        metric_dict["l0"] = []
        metric_dict["l1"] = []

    explained_variance_calc = ExplainedVarianceCalculator()
    if compute_variance_metrics:
        # explained_variance is left out of the dict here, since we don't want to naively
        # average over the batch dimension. This is handled later in the function.
        metric_dict["explained_variance_legacy"] = []
        metric_dict["mse"] = []
        metric_dict["cossim"] = []

    total_feature_acts = torch.zeros(sae.cfg.d_sae, device=sae.device)
    total_feature_prompts = torch.zeros(sae.cfg.d_sae, device=sae.device)
    total_tokens = 0
    total_x_hat_norm_squared = torch.zeros((), dtype=torch.float64, device="cpu")
    total_x_dot_x_hat = torch.zeros((), dtype=torch.float64, device="cpu")

    batch_iter = range(n_batches)
    if verbose:
        batch_iter = tqdm(batch_iter, desc="Sparsity and Variance Batches", leave=False)

    for _ in batch_iter:
        batch_tokens = activation_store.get_batch_tokens(eval_batch_size_prompts)

        if ignore_tokens:
            mask = torch.logical_not(
                torch.any(
                    torch.stack(
                        [batch_tokens == token for token in ignore_tokens], dim=0
                    ),
                    dim=0,
                )
            )
        else:
            mask = torch.ones_like(batch_tokens, dtype=torch.bool)
        flattened_mask = mask.flatten()

        # get cache
        _, cache = model.run_with_cache(
            batch_tokens,
            prepend_bos=False,
            names_filter=[hook_name],
            stop_at_layer=extract_stop_at_layer_from_tlens_hook_name(hook_name),
            **model_kwargs,
        )

        # we would include hook z, except that we now have base SAE's
        # which will do their own reshaping for hook z.
        has_head_dim_key_substrings = ["hook_q", "hook_k", "hook_v", "hook_z"]
        if hook_head_index is not None:
            original_act = cache[hook_name][:, :, hook_head_index]
        elif any(substring in hook_name for substring in has_head_dim_key_substrings):
            original_act = cache[hook_name].flatten(-2, -1)
        else:
            original_act = cache[hook_name]

        # normalise if necessary (necessary in training only, otherwise we should fold the scaling in)
        original_act_scaled = activation_scaler.scale(original_act)

        # send the (maybe normalised) activations into the SAE
        # forward() gives the full reconstruction for every architecture, e.g.
        # TemporalSAE adds codes predicted from context that decode() can't see
        sae_input = original_act_scaled.to(sae.device)
        sae_feature_activations = sae.encode(sae_input)
        with _disable_error_term(sae):
            sae_out_scaled = sae(sae_input).to(original_act_scaled.device)
        if sae_feature_activations.is_sparse:
            sae_feature_activations = sae_feature_activations.to_dense()
        del cache

        sae_out = activation_scaler.unscale(sae_out_scaled)

        flattened_sae_input = einops.rearrange(original_act, "b ctx d -> (b ctx) d")
        flattened_sae_feature_acts = einops.rearrange(
            sae_feature_activations, "b ctx d -> (b ctx) d"
        )
        flattened_sae_out = einops.rearrange(sae_out, "b ctx d -> (b ctx) d")

        # TODO: Clean this up.
        # apply mask.
        flattened_sae_input = flattened_sae_input[
            flattened_mask.to(flattened_sae_input.device)
        ]
        flattened_sae_feature_acts = flattened_sae_feature_acts[
            flattened_mask.to(flattened_sae_feature_acts.device)
        ]
        flattened_sae_out = flattened_sae_out[
            flattened_mask.to(flattened_sae_out.device)
        ]

        # Promote before squaring or reducing: float16 squared norms overflow
        # above 65504, and bfloat16 results are too coarse to compare SAEs.
        flattened_sae_input = flattened_sae_input.to(
            torch.promote_types(flattened_sae_input.dtype, torch.float32)
        )
        flattened_sae_out = flattened_sae_out.to(
            torch.promote_types(flattened_sae_out.dtype, torch.float32)
        )

        if compute_l2_norms:
            l2_norm_in = torch.norm(flattened_sae_input, dim=-1)
            l2_norm_out = torch.norm(flattened_sae_out, dim=-1)
            l2_norm_in_for_div = l2_norm_in.clone()
            l2_norm_in_for_div[torch.abs(l2_norm_in_for_div) < 0.0001] = 1
            l2_norm_ratio = l2_norm_out / l2_norm_in_for_div

            # Equation 10 from https://arxiv.org/abs/2404.16014
            # https://github.com/saprmarks/dictionary_learning/blob/main/evaluation.py
            x_hat_norm_squared = torch.norm(flattened_sae_out, dim=-1) ** 2
            x_dot_x_hat = (flattened_sae_input * flattened_sae_out).sum(dim=-1)
            total_x_hat_norm_squared += safe_to(
                x_hat_norm_squared.sum(), "cpu", torch.float64
            )
            total_x_dot_x_hat += safe_to(x_dot_x_hat.sum(), "cpu", torch.float64)

            metric_dict["l2_norm_in"].append(l2_norm_in)
            metric_dict["l2_norm_out"].append(l2_norm_out)
            metric_dict["l2_ratio"].append(l2_norm_ratio)

        if compute_sparsity_metrics:
            # != 0 rather than > 0 so that negative-but-active features (e.g.
            # bidirectional architectures like AbsTopK) are counted. This is a
            # no-op for ReLU-based architectures, whose activations are >= 0.
            l0 = (flattened_sae_feature_acts != 0).sum(dim=-1).float()
            # abs() before summing so the L1 metric aggregates activation
            # magnitudes; without it, signed activations (e.g. AbsTopK) can
            # cancel or yield a negative "L1". No-op for ReLU-based SAEs (>= 0).
            l1 = flattened_sae_feature_acts.abs().sum(
                dim=-1,
                dtype=torch.promote_types(
                    flattened_sae_feature_acts.dtype, torch.float32
                ),
            )
            metric_dict["l0"].append(l0)
            metric_dict["l1"].append(l1)

        if compute_variance_metrics:
            resid_sum_of_squares = (
                (flattened_sae_input - flattened_sae_out).pow(2).sum(dim=-1)
            )

            # Explained variance (old, incorrect, formula)
            batched_variance_sum = (
                (flattened_sae_input - flattened_sae_input.mean(dim=0))
                .pow(2)
                .sum(dim=-1)
            )
            explained_variance_legacy = 1 - resid_sum_of_squares / batched_variance_sum
            metric_dict["explained_variance_legacy"].append(explained_variance_legacy)
            explained_variance_calc.add_batch(
                sae_output=flattened_sae_out, hidden_acts=flattened_sae_input
            )

            # F.cosine_similarity returns 0 (not NaN) when either vector has zero norm
            cossim = torch.nn.functional.cosine_similarity(
                flattened_sae_input, flattened_sae_out, dim=-1
            )

            # Per-token squared reconstruction error ||x - x_hat||^2, averaged
            # over all tokens after the eval loop. Matches the training MSE
            # convention of sum over dimensions, mean over tokens.
            metric_dict["mse"].append(resid_sum_of_squares)
            metric_dict["cossim"].append(cossim)

        if compute_featurewise_density_statistics:
            masked_sae_feature_activations = sae_feature_activations * mask.unsqueeze(
                -1
            ).to(sae_feature_activations.device)
            # != 0 rather than > 0 so that negative-but-active features (e.g.
            # bidirectional architectures like AbsTopK) are counted. This is a
            # no-op for ReLU-based architectures, whose activations are >= 0.
            sae_feature_activations_bool = (masked_sae_feature_activations != 0).float()
            total_feature_acts += sae_feature_activations_bool.sum(dim=1).sum(dim=0)
            total_feature_prompts += (sae_feature_activations_bool.sum(dim=1) > 0).sum(
                dim=0
            )
            # total_tokens is divided by total_feature_acts (on sae.device)
            # below, so accumulate on the SAE device.
            total_tokens += mask.sum().to(sae.device)

    # Aggregate scalar metrics
    metrics: dict[str, float] = {}
    for metric_name, metric_values in metric_dict.items():
        # Average in float64 on CPU (MPS has no float64): a bfloat16 or float16
        # mean is rounded to that dtype (about 3 significant digits for bfloat16).
        metric_values_64 = safe_to(torch.cat(metric_values), "cpu", torch.float64)
        metrics[f"{metric_name}"] = metric_values_64.mean().item()

    if compute_l2_norms:
        metrics["relative_reconstruction_bias"] = (
            total_x_hat_norm_squared / total_x_dot_x_hat
        ).item()

    # calculate explained variance
    if compute_variance_metrics:
        metrics["explained_variance"] = explained_variance_calc.compute()

    # Aggregate feature-wise metrics
    # These counts are only accumulated when density statistics are requested.
    # Otherwise they stay at zero and dividing them would give all-NaN metrics.
    feature_metrics: dict[str, list[float]] = {}
    if compute_featurewise_density_statistics:
        feature_metrics["feature_density"] = (
            total_feature_acts / total_tokens
        ).tolist()
        feature_metrics["consistent_activation_heuristic"] = (
            total_feature_acts / total_feature_prompts
        ).tolist()

    return metrics, feature_metrics


@torch.no_grad()
def get_recons_loss(
    sae: SAE[Any],
    model: HookedRootModule,
    activation_scaler: ActivationScaler,
    batch_tokens: torch.Tensor,
    compute_kl: bool,
    compute_ce_loss: bool,
    ignore_tokens: list[int] | None = None,
    model_kwargs: Mapping[str, Any] = {},
    hook_name: str | None = None,
) -> dict[str, Any]:
    hook_name = hook_name or sae.cfg.metadata.hook_name
    head_index = sae.cfg.metadata.hook_head_index

    if hook_name is None:
        raise ValueError("hook_name must be provided")

    original_logits, original_ce_loss = model(
        batch_tokens, return_type="both", loss_per_token=True, **model_kwargs
    )

    if ignore_tokens:
        mask = torch.logical_not(
            torch.any(
                torch.stack([batch_tokens == token for token in ignore_tokens], dim=0),
                dim=0,
            )
        )
    else:
        mask = torch.ones_like(batch_tokens, dtype=torch.bool)
    # The replacement hook moves activations to sae.device for the SAE forward
    # pass; mask is consumed alongside those activations in torch.where, so it
    # must live on the same device.
    mask = mask.to(sae.device)

    metrics = {}

    # TODO(tomMcGrath): the rescaling below is a bit of a hack and could probably be tidied up
    def standard_replacement_hook(activations: torch.Tensor, hook: Any):  # noqa: ARG001
        original_device = activations.device
        activations = activations.to(sae.device)

        # Handle rescaling if SAE expects it
        scaled_activations = activation_scaler.scale(activations)

        # forward() rather than decode(encode()) so architectures that add terms
        # in forward() (e.g. TemporalSAE's predicted codes) are reconstructed fully
        with _disable_error_term(sae):
            new_activations = sae(scaled_activations).to(activations.dtype)

        # Unscale if activations were scaled prior to going into the SAE
        new_activations = activation_scaler.unscale(new_activations)

        new_activations = torch.where(mask[..., None], new_activations, activations)

        return new_activations.to(original_device)

    def all_head_replacement_hook(activations: torch.Tensor, hook: Any):
        return standard_replacement_hook(activations.flatten(-2, -1), hook).reshape(
            activations.shape
        )

    def single_head_replacement_hook(activations: torch.Tensor, hook: Any):
        activations = activations.clone()
        activations[:, :, head_index] = standard_replacement_hook(
            activations[:, :, head_index], hook
        )
        return activations

    # The ablation baseline zeroes the same positions the SAE replaces, so excluded
    # tokens (e.g. BOS) keep their original activations in both runs.
    def standard_zero_ablate_hook(activations: torch.Tensor, hook: Any):  # noqa: ARG001
        original_device = activations.device
        activations = activations.to(sae.device)
        token_mask = mask.reshape(mask.shape + (1,) * (activations.ndim - mask.ndim))
        return activations.masked_fill(token_mask, 0).to(original_device)

    def single_head_zero_ablate_hook(activations: torch.Tensor, hook: Any):  # noqa: ARG001
        activations = activations.clone()
        activations[:, :, head_index] = standard_zero_ablate_hook(
            activations[:, :, head_index], hook
        )
        return activations

    # we would include hook z, except that we now have base SAE's
    # which will do their own reshaping for hook z.
    has_head_dim_key_substrings = ["hook_q", "hook_k", "hook_v", "hook_z"]
    if any(substring in hook_name for substring in has_head_dim_key_substrings):
        if head_index is None:
            replacement_hook = all_head_replacement_hook
            zero_ablate_hook = standard_zero_ablate_hook
        else:
            replacement_hook = single_head_replacement_hook
            zero_ablate_hook = single_head_zero_ablate_hook
    else:
        replacement_hook = standard_replacement_hook
        zero_ablate_hook = standard_zero_ablate_hook

    recons_logits, recons_ce_loss = model.run_with_hooks(
        batch_tokens,
        return_type="both",
        fwd_hooks=[(hook_name, partial(replacement_hook))],
        loss_per_token=True,
        **model_kwargs,
    )

    zero_abl_logits, zero_abl_ce_loss = model.run_with_hooks(
        batch_tokens,
        return_type="both",
        fwd_hooks=[(hook_name, zero_ablate_hook)],
        loss_per_token=True,
        **model_kwargs,
    )

    if compute_kl:
        recons_kl_div = _kl(original_logits, recons_logits)
        zero_abl_kl_div = _kl(original_logits, zero_abl_logits)
        metrics["kl_div_with_sae"] = recons_kl_div
        metrics["kl_div_with_ablation"] = zero_abl_kl_div

    if compute_ce_loss:
        metrics["ce_loss_with_sae"] = recons_ce_loss
        metrics["ce_loss_without_sae"] = original_ce_loss
        metrics["ce_loss_with_ablation"] = zero_abl_ce_loss

    return metrics


def _kl(original_logits: torch.Tensor, new_logits: torch.Tensor):
    # Computes the log-probabilities of the new logits (approximation).
    log_probs_new = torch.nn.functional.log_softmax(new_logits, dim=-1)
    # Computes the probabilities of the original logits (true distribution).
    probs_orig = torch.nn.functional.softmax(original_logits, dim=-1)
    # Compute the KL divergence. torch.nn.functional.kl_div expects the first argument to be the log
    # probabilities of the approximation (new), and the second argument to be the true distribution
    # (original) as probabilities. This computes KL(original || new).
    kl = torch.nn.functional.kl_div(log_probs_new, probs_orig, reduction="none")
    return kl.sum(dim=-1)


def all_loadable_saes() -> list[tuple[str, str, float, float]]:
    all_loadable_saes = []
    saes_directory = get_pretrained_saes_directory()
    for release, lookup in tqdm(saes_directory.items()):
        for sae_name in lookup.saes_map:
            expected_var_explained = lookup.expected_var_explained[sae_name]
            expected_l0 = lookup.expected_l0[sae_name]
            all_loadable_saes.append(
                (release, sae_name, expected_var_explained, expected_l0)
            )

    return all_loadable_saes


def get_saes_from_regex(
    sae_regex_pattern: str, sae_block_pattern: str
) -> list[tuple[str, str, float, float]]:
    sae_regex_compiled = re.compile(sae_regex_pattern)
    sae_block_compiled = re.compile(sae_block_pattern)
    all_saes = all_loadable_saes()
    return [
        sae
        for sae in all_saes
        if sae_regex_compiled.fullmatch(sae[0]) and sae_block_compiled.fullmatch(sae[1])
    ]


# the EvalConfig metrics which can each be requested with a CLI flag of the same name
_COMPUTE_FLAGS = (
    "compute_kl",
    "compute_ce_loss",
    "compute_l2_norms",
    "compute_sparsity_metrics",
    "compute_variance_metrics",
    "compute_featurewise_density_statistics",
    "compute_featurewise_weight_based_metrics",
)


def nested_dict() -> defaultdict[Any, Any]:
    return defaultdict(nested_dict)


class MultipleEvalsError(RuntimeError):
    """
    Raised by `multiple_evals` after trying every SAE, if any of them failed.

    `results` holds the evals which succeeded, and `failures` holds a
    (release, sae_id, error) tuple for each SAE which failed.
    """

    def __init__(
        self,
        results: list[dict[str, Any]],
        failures: list[tuple[str, str, str]],
    ):
        self.results = results
        self.failures = failures
        failed = ", ".join(
            f"{release}/{sae_id} ({error})" for release, sae_id, error in failures
        )
        super().__init__(f"Failed to evaluate {len(failures)} SAE(s): {failed}")


def multiple_evals(
    sae_regex_pattern: str,
    sae_block_pattern: str,
    n_eval_reconstruction_batches: int,
    n_eval_sparsity_variance_batches: int,
    eval_batch_size_prompts: int = 8,
    datasets: list[str] = ["Skylion007/openwebtext"],
    dataset_trust_remote_code: bool = False,
    ctx_lens: list[int] = [128],
    output_dir: str = "eval_results",
    verbose: bool = False,
    compute_metrics: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run evals on every pretrained SAE matching the patterns.

    `compute_metrics` names the `EvalConfig.compute_*` metrics to compute. All of
    them are computed if it's empty or None.

    Each result is written to its own JSON file in `output_dir` as soon as it's
    computed. If an SAE raises an exception, the remaining SAEs are still
    evaluated, and then `MultipleEvalsError` is raised with the successful results.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    filtered_saes = get_saes_from_regex(sae_regex_pattern, sae_block_pattern)

    if len(filtered_saes) == 0:
        raise ValueError("No SAEs matched the given regex patterns")

    eval_results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    eval_config = get_eval_everything_config(
        batch_size_prompts=eval_batch_size_prompts,
        n_eval_reconstruction_batches=n_eval_reconstruction_batches,
        n_eval_sparsity_variance_batches=n_eval_sparsity_variance_batches,
    )
    if compute_metrics:
        eval_config = replace(
            eval_config, **{flag: flag in compute_metrics for flag in _COMPUTE_FLAGS}
        )

    current_model = None
    current_model_key = None
    activation_store = None
    failures: list[tuple[str, str, str]] = []
    for sae_release_name, sae_id, _, _ in tqdm(filtered_saes):
        try:
            sae = SAE.from_pretrained(
                release=sae_release_name,  # see other options in sae_lens/pretrained_saes.yaml
                sae_id=sae_id,  # won't always be a hook point
                device=device,
            )

            # move SAE to device if not there already
            sae.to(device)

            # SAEs of the same model can need different weight processing
            model_name = sae.cfg.metadata.model_name
            model_kwargs = sae.cfg.metadata.model_from_pretrained_kwargs or {}
            if current_model_key != (model_name, model_kwargs):
                # free the old model first: the store of the last SAE holds it too
                current_model = activation_store = None
                current_model_key = None
                current_model = load_model(
                    default_model_class_name(),
                    model_name,
                    device=device,
                    model_from_pretrained_kwargs=model_kwargs,
                )
                # only set once loading succeeds, so a failed load is tried again
                current_model_key = (model_name, model_kwargs)
            assert current_model is not None

            for ctx_len in ctx_lens:
                for dataset in datasets:
                    activation_store = ActivationsStore.from_sae(
                        current_model,
                        sae,
                        context_size=ctx_len,
                        dataset=dataset,
                        dataset_trust_remote_code=dataset_trust_remote_code,
                    )
                    activation_store.shuffle_input_dataset(seed=42)

                    eval_metrics = nested_dict()
                    eval_metrics["unique_id"] = f"{sae_release_name}-{sae_id}"
                    eval_metrics["sae_set"] = f"{sae_release_name}"
                    eval_metrics["sae_id"] = f"{sae_id}"
                    eval_metrics["eval_cfg"]["context_size"] = ctx_len
                    eval_metrics["eval_cfg"]["dataset"] = dataset
                    eval_metrics["eval_cfg"]["library_version"] = (
                        eval_config.library_version
                    )
                    eval_metrics["eval_cfg"]["git_hash"] = eval_config.git_hash

                    scalar_metrics, feature_metrics = run_evals(
                        sae=sae,
                        activation_store=activation_store,
                        activation_scaler=ActivationScaler(),
                        model=current_model,
                        eval_config=eval_config,
                        verbose=verbose,
                    )
                    eval_metrics["metrics"] = scalar_metrics
                    eval_metrics["feature_metrics"] = feature_metrics

                    # Add SAE config
                    eval_metrics["sae_cfg"] = sae.cfg.to_dict()

                    # Add eval config
                    eval_metrics["eval_cfg"].update(eval_config.__dict__)

                    _write_result_json(eval_metrics, output_path)
                    eval_results.append(eval_metrics)
        except Exception as e:
            logger.exception(f"Failed to evaluate {sae_release_name}/{sae_id}")
            # keep only the message: the traceback would keep tensors alive
            failures.append((sae_release_name, sae_id, f"{type(e).__name__}: {e}"))

    if failures:
        raise MultipleEvalsError(eval_results, failures)
    return eval_results


def run_evaluations(args: argparse.Namespace) -> list[dict[str, Any]]:
    # Filter SAEs based on regex patterns
    filtered_saes = get_saes_from_regex(args.sae_regex_pattern, args.sae_block_pattern)

    num_sae_sets = len(set(sae_set for sae_set, _, _, _ in filtered_saes))
    num_all_sae_ids = len(filtered_saes)

    print("Filtered SAEs based on provided patterns:")
    print(f"Number of SAE sets: {num_sae_sets}")
    print(f"Total number of SAE IDs: {num_all_sae_ids}")

    return multiple_evals(
        sae_regex_pattern=args.sae_regex_pattern,
        sae_block_pattern=args.sae_block_pattern,
        n_eval_reconstruction_batches=args.n_eval_reconstruction_batches,
        n_eval_sparsity_variance_batches=args.n_eval_sparsity_variance_batches,
        eval_batch_size_prompts=args.batch_size_prompts,
        datasets=args.datasets,
        dataset_trust_remote_code=args.dataset_trust_remote_code,
        ctx_lens=args.ctx_lens,
        output_dir=args.output_dir,
        verbose=args.verbose,
        compute_metrics=[flag for flag in _COMPUTE_FLAGS if getattr(args, flag, False)],
    )


def replace_non_finite_with_none(obj: Any) -> Any:
    # NaN and +/-inf are not valid JSON. They become null rather than a number
    # such as -1, which is a plausible value for several metrics
    # (e.g. ce_loss_score, kl_div_score, explained_variance, cossim).
    if isinstance(obj, dict):
        return {k: replace_non_finite_with_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_non_finite_with_none(item) for item in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_result_json(result: dict[str, Any], output_path: Path) -> None:
    json_filename = f"{result['unique_id']}_{result['eval_cfg']['context_size']}_{result['eval_cfg']['dataset']}.json".replace(
        "/", "_"
    )
    # serialize first, so that an error doesn't leave a truncated file
    contents = json.dumps(replace_non_finite_with_none(result), indent=2)
    (output_path / json_filename).write_text(contents)


def process_results(
    eval_results: list[dict[str, Any]], output_dir: str
) -> dict[str, list[Path] | Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Replace NaNs and infinities with None (null in JSON) in each result
    cleaned_results = [replace_non_finite_with_none(result) for result in eval_results]

    # Save individual JSON files
    for result in cleaned_results:
        _write_result_json(result, output_path)

    # Save all results in a single JSON file
    with open(output_path / "all_eval_results.json", "w") as f:
        json.dump(cleaned_results, f, indent=2)

    # Convert to DataFrame and save as CSV
    df = pd.json_normalize(cleaned_results)
    df.to_csv(output_path / "all_eval_results.csv", index=False)

    return {
        "individual_jsons": list(output_path.glob("*.json")),
        "combined_json": output_path / "all_eval_results.json",
        "csv": output_path / "all_eval_results.csv",
    }


def process_args(args: list[str]) -> argparse.Namespace:
    arg_parser = argparse.ArgumentParser(
        description="Run evaluations on SAEs",
        epilog="All metrics are computed unless one or more --compute_* flags are "
        "given, in which case only those are computed.",
    )
    arg_parser.add_argument(
        "sae_regex_pattern",
        type=str,
        help="Regex pattern to match SAE names. Can be an entire SAE name to match a specific SAE.",
    )
    arg_parser.add_argument(
        "sae_block_pattern",
        type=str,
        help="Regex pattern to match SAE block names. Can be an entire block name to match a specific block.",
    )
    arg_parser.add_argument(
        "--batch_size_prompts",
        type=int,
        default=16,
        help="Batch size for evaluation prompts.",
    )
    arg_parser.add_argument(
        "--n_eval_reconstruction_batches",
        type=int,
        default=10,
        help="Number of evaluation batches for reconstruction metrics.",
    )
    arg_parser.add_argument(
        "--compute_kl",
        action="store_true",
        help="Compute KL divergence.",
    )
    arg_parser.add_argument(
        "--compute_ce_loss",
        action="store_true",
        help="Compute cross-entropy loss.",
    )
    arg_parser.add_argument(
        "--n_eval_sparsity_variance_batches",
        type=int,
        default=1,
        help="Number of evaluation batches for sparsity and variance metrics.",
    )
    arg_parser.add_argument(
        "--compute_l2_norms",
        action="store_true",
        help="Compute L2 norms.",
    )
    arg_parser.add_argument(
        "--compute_sparsity_metrics",
        action="store_true",
        help="Compute sparsity metrics.",
    )
    arg_parser.add_argument(
        "--compute_variance_metrics",
        action="store_true",
        help="Compute variance metrics.",
    )
    arg_parser.add_argument(
        "--compute_featurewise_density_statistics",
        action="store_true",
        help="Compute featurewise density statistics.",
    )
    arg_parser.add_argument(
        "--compute_featurewise_weight_based_metrics",
        action="store_true",
        help="Compute featurewise weight-based metrics.",
    )
    arg_parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Skylion007/openwebtext"],
        help="Datasets to evaluate on, such as 'Skylion007/openwebtext' or 'monology/pile-uncopyrighted'.",
    )
    arg_parser.add_argument(
        "--dataset_trust_remote_code",
        action="store_true",
        help="Allow execution of remote code when loading datasets for evaluation.",
    )
    arg_parser.add_argument(
        "--ctx_lens",
        nargs="+",
        type=int,
        default=[128],
        help="Context lengths to evaluate on.",
    )
    arg_parser.add_argument(
        "--output_dir",
        type=str,
        default="eval_results",
        help="Directory to save evaluation results",
    )
    arg_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output with tqdm loaders.",
    )

    return arg_parser.parse_args(args)


def run_evals_cli(args: list[str]) -> None:
    opts = process_args(args)
    failures: list[tuple[str, str, str]] = []
    try:
        eval_results = run_evaluations(opts)
    except MultipleEvalsError as e:
        eval_results, failures = e.results, e.failures

    # don't write empty combined files if every SAE failed
    if eval_results or not failures:
        output_files = process_results(eval_results, opts.output_dir)

        print("Evaluation complete. Output files:")
        print(f"Individual JSONs: {len(output_files['individual_jsons'])}")  # type: ignore
        print(f"Combined JSON: {output_files['combined_json']}")
        print(f"CSV: {output_files['csv']}")

    if failures:
        print(f"Failed to evaluate {len(failures)} SAE(s):")
        for release, sae_id, error in failures:
            print(f"  {release}/{sae_id} ({error})")
        sys.exit(1)


if __name__ == "__main__":
    run_evals_cli(sys.argv[1:])
