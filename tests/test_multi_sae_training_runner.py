from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file

from sae_lens import (
    MultiSAETrainingRunner,
    MultiSAETrainingRunnerConfig,
    StandardTrainingSAEConfig,
    TopKTrainingSAEConfig,
)
from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.config import LoggingConfig
from sae_lens.multi_sae_training_runner import InterruptedException, PerSAEEvaluator
from sae_lens.saes.sae import TrainingSAE, TrainingSAEConfig
from sae_lens.saes.standard_sae import StandardTrainingSAE
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.training.multi_sae_trainer import MultiSAETrainer
from sae_lens.training.prefetch import PrefetchingIterator
from tests.helpers import TINYSTORIES_MODEL, load_model_cached

if TYPE_CHECKING or has_hooked_transformer():
    from transformer_lens import HookedTransformer


@pytest.fixture
def ts_model() -> HookedTransformer:
    return load_model_cached(TINYSTORIES_MODEL)


@pytest.fixture
def dataset() -> Dataset:
    return Dataset.from_list(
        [{"text": f"the quick brown fox {i} jumps over"} for i in range(200)]
    )


def _build_cfg(
    *,
    saes: Mapping[str, TrainingSAEConfig],
    hook_names: dict[str, str] | str,
    output_path: str | None = None,
    checkpoint_path: str | None = None,
    n_checkpoints: int = 0,
    save_final_checkpoint: bool = False,
    training_tokens: int = 32,
    logger: LoggingConfig | None = None,
    evaluator: PerSAEEvaluator | None = None,
    feature_sampling_window: int = 2000,
    n_eval_batches: int = 10,
    prefetch_llm_batches: bool | int = False,
    resume_from_checkpoint: str | None = None,
    exclude_special_tokens: bool | list[int] = False,
    hook_head_indices: dict[str, int | None] | int | None = None,
) -> MultiSAETrainingRunnerConfig:
    return MultiSAETrainingRunnerConfig(
        saes=saes,
        hook_names=hook_names,
        hook_head_indices=hook_head_indices,
        exclude_special_tokens=exclude_special_tokens,
        model_name=TINYSTORIES_MODEL,
        dataset_path="placeholder",  # override_dataset is used
        streaming=False,
        context_size=8,
        n_sequences_in_buffer=2,
        training_tokens=training_tokens,
        store_batch_size_prompts=4,
        train_batch_size_tokens=4,
        prepend_bos=True,
        device="cpu",
        dtype="float32",
        seqpos_slice=(None,),
        activations_mixing_fraction=0.0,
        lr=1e-3,
        logger=logger if logger is not None else LoggingConfig(log_to_wandb=False),
        evaluator=evaluator,
        feature_sampling_window=feature_sampling_window,
        n_eval_batches=n_eval_batches,
        prefetch_llm_batches=prefetch_llm_batches,
        n_checkpoints=n_checkpoints,
        checkpoint_path=checkpoint_path,
        save_final_checkpoint=save_final_checkpoint,
        resume_from_checkpoint=resume_from_checkpoint,
        output_path=output_path,
    )


def test_multi_sae_runner_trains_two_saes_at_same_hook(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={
            "low_l1": StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
            "high_l1": StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1.0,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
        },
        hook_names="blocks.0.hook_mlp_out",
        output_path=str(tmp_path / "out"),
        training_tokens=32,
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    saes = runner.run()

    assert set(saes.keys()) == {"low_l1", "high_l1"}
    # Output dirs exist with weights/cfg/sparsity files per SAE
    assert (tmp_path / "out" / "low_l1" / "sae_weights.safetensors").exists()
    assert (tmp_path / "out" / "high_l1" / "sae_weights.safetensors").exists()
    assert (tmp_path / "out" / "runner_cfg.json").exists()
    # Each SAE gets its own log-feature-sparsity tensor of shape (d_sae,).
    for name in ("low_l1", "high_l1"):
        sparsity = load_file(tmp_path / "out" / name / "sparsity.safetensors")[
            "sparsity"
        ]
        assert sparsity.shape == (saes[name].cfg.d_sae,)
    # Both SAEs should have non-zero W_dec (training did something)
    for sae in saes.values():
        assert sae.W_dec.abs().sum().item() > 0


def test_multi_sae_runner_trains_two_saes_at_different_hooks(
    ts_model: HookedTransformer, dataset: Dataset
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={
            "resid": StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
            "topk_mlp": TopKTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                k=4,
                normalize_activations="none",
                decoder_init_norm=0.1,
                dtype="float32",
                device="cpu",
            ),
        },
        hook_names={
            "resid": "blocks.0.hook_resid_pre",
            "topk_mlp": "blocks.0.hook_mlp_out",
        },
        training_tokens=32,
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    saes = runner.run()

    assert set(saes.keys()) == {"resid", "topk_mlp"}
    assert saes["resid"].cfg.metadata.hook_name == "blocks.0.hook_resid_pre"
    assert saes["topk_mlp"].cfg.metadata.hook_name == "blocks.0.hook_mlp_out"
    assert saes["resid"].cfg.metadata.training_architecture == "standard"
    assert saes["topk_mlp"].cfg.metadata.training_architecture == "topk"
    assert (
        saes["topk_mlp"].cfg.metadata.training_architecture_details
        == cfg.saes["topk_mlp"].get_training_architecture_details()
    )
    assert 0 < saes["resid"].cfg.metadata["l0"] <= 32
    # topk with k=4 caps the mean l0 at 4
    assert 0 < saes["topk_mlp"].cfg.metadata["l0"] <= 4
    # far fewer steps have run than the 1000-step dead feature window
    assert saes["resid"].cfg.metadata["num_dead_features"] == 0
    assert saes["topk_mlp"].cfg.metadata["num_dead_features"] == 0


def test_multi_sae_runner_resume_from_checkpoint(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    d_in = ts_model.cfg.d_model

    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        checkpoint_path=str(tmp_path / "ckpt"),
        save_final_checkpoint=True,
        training_tokens=64,
    )
    MultiSAETrainingRunner(cfg, override_model=ts_model, override_dataset=dataset).run()

    final_dirs = list(Path(cfg.checkpoint_path).glob("final_*"))  # type: ignore[arg-type]
    assert final_dirs, "expected a final_<n> checkpoint dir"
    final_dir = final_dirs[0]
    checkpointed_w_dec = load_file(final_dir / "a" / "sae_weights.safetensors")["W_dec"]

    # Resume from the final checkpoint at the same token budget: fit() should
    # see the budget already met and return the loaded SAEs untouched.
    resume_cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        training_tokens=64,
        resume_from_checkpoint=str(final_dir),
    )
    resumed = MultiSAETrainingRunner(
        resume_cfg, override_model=ts_model, override_dataset=dataset
    ).run()

    torch.testing.assert_close(resumed["a"].W_dec, checkpointed_w_dec)
    assert (final_dir / "runner_cfg.json").exists()


def test_multi_sae_runner_restores_the_activations_store_before_prefetching_when_resuming(
    monkeypatch: pytest.MonkeyPatch,
    ts_model: HookedTransformer,
    dataset: Dataset,
    tmp_path: Path,
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        checkpoint_path=str(tmp_path / "ckpt"),
        save_final_checkpoint=True,
        training_tokens=64,
    )
    MultiSAETrainingRunner(cfg, override_model=ts_model, override_dataset=dataset).run()
    final_dir = next(Path(cfg.checkpoint_path).glob("final_*"))  # type: ignore[arg-type]
    n_dataset_processed = load_file(final_dir / "activations_store_state.safetensors")[
        "n_dataset_processed"
    ].item()
    assert n_dataset_processed > 0

    resume_cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        training_tokens=128,
        resume_from_checkpoint=str(final_dir),
        prefetch_llm_batches=True,
    )
    runner = MultiSAETrainingRunner(
        resume_cfg, override_model=ts_model, override_dataset=dataset
    )
    n_dataset_processed_at_prefetch_start: list[int] = []
    original_init = PrefetchingIterator.__init__

    def record_and_init(self: PrefetchingIterator[Any], *args: Any, **kwargs: Any):
        n_dataset_processed_at_prefetch_start.append(
            runner.activations_store.n_dataset_processed
        )
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(PrefetchingIterator, "__init__", record_and_init)
    runner.run()

    assert n_dataset_processed_at_prefetch_start == [n_dataset_processed]


def test_multi_sae_runner_config_validates_d_in_mismatch(ts_model: HookedTransformer):
    d_in = ts_model.cfg.d_model
    with pytest.raises(ValueError, match="must have the same d_in"):
        _build_cfg(
            saes={
                "a": StandardTrainingSAEConfig(
                    d_in=d_in,
                    d_sae=32,
                    decoder_init_norm=0.1,
                    dtype="float32",
                    device="cpu",
                ),
                "b": StandardTrainingSAEConfig(
                    d_in=d_in + 1,  # mismatched d_in at the same hook
                    d_sae=32,
                    decoder_init_norm=0.1,
                    dtype="float32",
                    device="cpu",
                ),
            },
            hook_names="blocks.0.hook_mlp_out",
        )


def test_multi_sae_runner_config_rejects_mismatched_hook_keys():
    with pytest.raises(ValueError, match="missing|extra"):
        MultiSAETrainingRunnerConfig(
            saes={
                "a": StandardTrainingSAEConfig(
                    d_in=64,
                    d_sae=32,
                    decoder_init_norm=0.1,
                    dtype="float32",
                    device="cpu",
                ),
            },
            hook_names={"b": "blocks.0.hook_mlp_out"},  # mismatch
            logger=LoggingConfig(log_to_wandb=False),
        )


@pytest.mark.parametrize("seqpos_slice", [(None, None, -1), (5, 5), (8, None)])
def test_multi_sae_runner_config_rejects_invalid_seqpos_slice(
    seqpos_slice: tuple[int | None, ...],
):
    with pytest.raises(ValueError, match="step_size|empty range"):
        MultiSAETrainingRunnerConfig(
            saes={"a": StandardTrainingSAEConfig(d_in=64, d_sae=32)},
            hook_names="blocks.0.hook_mlp_out",
            context_size=8,
            seqpos_slice=seqpos_slice,
            logger=LoggingConfig(log_to_wandb=False),
        )


def test_multi_sae_runner_config_n_batches_in_buffer_deprecated_usage():
    with pytest.warns(
        DeprecationWarning,
        match=r"n_batches_in_buffer=6 buffers 6 sequences.*n_sequences_in_buffer=24 \(4x the memory\)",
    ) as record:
        cfg = MultiSAETrainingRunnerConfig(
            saes={"a": StandardTrainingSAEConfig(d_in=64, d_sae=32)},
            hook_names="blocks.0.hook_mlp_out",
            n_batches_in_buffer=6,
            store_batch_size_prompts=4,
            logger=LoggingConfig(log_to_wandb=False),
        )
    assert cfg.n_sequences_in_buffer == 6
    assert record[0].filename == __file__


class _UncopyableEvaluator:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __call__(
        self, _sae: TrainingSAE[Any], _data_view: Any, _scaler: Any
    ) -> dict[str, float]:
        return {}


def test_multi_sae_runner_config_to_dict_does_not_copy_the_evaluator():
    def build_cfg(evaluator: PerSAEEvaluator | None) -> MultiSAETrainingRunnerConfig:
        return MultiSAETrainingRunnerConfig(
            saes={"a": StandardTrainingSAEConfig(d_in=64, d_sae=32)},
            hook_names="blocks.0.hook_mlp_out",
            checkpoint_path=None,
            logger=LoggingConfig(log_to_wandb=False),
            evaluator=evaluator,
        )

    evaluator = _UncopyableEvaluator()
    cfg = build_cfg(evaluator)
    cfg_dict = cfg.to_dict()

    assert "evaluator" not in cfg_dict
    assert cfg_dict == build_cfg(None).to_dict()
    assert cfg.evaluator is evaluator


def test_multi_sae_runner_config_accepts_per_sae_hook_head_indices_dict(
    ts_model: HookedTransformer,
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names={"a": "blocks.0.hook_resid_pre", "b": "blocks.0.hook_mlp_out"},
        hook_head_indices={"a": 2, "b": None},
    )
    assert cfg.hook_head_indices_per_sae == {"a": 2, "b": None}


def test_multi_sae_runner_config_rejects_unknown_hook_head_index_keys(
    ts_model: HookedTransformer,
):
    d_in = ts_model.cfg.d_model
    with pytest.raises(ValueError, match="hook_head_indices has unknown keys"):
        _build_cfg(
            saes={"a": _std_sae_cfg(d_in)},
            hook_names="blocks.0.hook_mlp_out",
            hook_head_indices={"a": 0, "ghost": 1},
        )


def test_multi_sae_runner_smoke_loss_decreases(
    ts_model: HookedTransformer, dataset: Dataset
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={
            "a": StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
            "b": StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
        },
        hook_names="blocks.0.hook_mlp_out",
        training_tokens=200,  # ~50 steps
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    saes = runner.run()

    # Build a fresh store for a post-training reconstruction check (the
    # runner's store has already been exhausted by fit()).
    hook = "blocks.0.hook_mlp_out"
    eval_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        dataset=dataset,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        streaming=False,
        context_size=cfg.context_size,
        n_sequences_in_buffer=2,
        total_training_tokens=cfg.training_tokens,
        store_batch_size_prompts=cfg.store_batch_size_prompts,
        train_batch_size_tokens=cfg.train_batch_size_tokens,
        prepend_bos=cfg.prepend_bos,
        normalize_activations="none",
        device=torch.device(cfg.device),
        dtype=cfg.dtype,
        seqpos_slice=cfg.seqpos_slice,
        activations_mixing_fraction=0.0,
    )
    batch = next(eval_store.get_multi_hook_data_loader())[hook]
    for sae in saes.values():
        recon = sae(batch)
        per_sample_mse = (recon - batch).pow(2).sum(-1).mean()
        # crude: trained reconstruction error should be less than the input's own variance
        baseline = batch.pow(2).sum(-1).mean()
        assert per_sample_mse < baseline, (
            f"reconstruction worse than zero baseline: {per_sample_mse.item()} vs "
            f"{baseline.item()}"
        )


def _std_sae_cfg(d_in: int) -> StandardTrainingSAEConfig:
    return StandardTrainingSAEConfig(
        d_in=d_in,
        d_sae=32,
        l1_coefficient=1e-3,
        decoder_init_norm=0.1,
        normalize_activations="none",
        dtype="float32",
        device="cpu",
    )


def test_multi_sae_runner_stops_prefetch_thread_after_run(
    monkeypatch: pytest.MonkeyPatch, ts_model: HookedTransformer, dataset: Dataset
):
    prefetchers: list[PrefetchingIterator[Any]] = []
    original_init = PrefetchingIterator.__init__

    def init_and_record(self: PrefetchingIterator[Any], *args: Any, **kwargs: Any):
        original_init(self, *args, **kwargs)
        prefetchers.append(self)

    monkeypatch.setattr(PrefetchingIterator, "__init__", init_and_record)

    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(ts_model.cfg.d_model)},
        hook_names="blocks.0.hook_mlp_out",
        prefetch_llm_batches=2,
    )
    MultiSAETrainingRunner(cfg, override_model=ts_model, override_dataset=dataset).run()

    assert len(prefetchers) == 1
    assert not prefetchers[0]._thread.is_alive()


def test_multi_sae_runner_logs_per_sae_metrics_to_wandb(
    ts_model: HookedTransformer,
    dataset: Dataset,
    tmp_path: Path,
    captured_wandb_logs: list[dict[str, Any]],
):
    d_in = ts_model.cfg.d_model

    def user_evaluator(
        _sae: TrainingSAE[Any], data_view: Any, _scaler: Any
    ) -> dict[str, float]:
        batch = next(data_view)
        return {"custom/batch_abs_mean": batch.abs().mean().item()}

    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        output_path=str(tmp_path / "out"),
        training_tokens=32,
        # log_frequency=2 means some steps log and some skip, exercising both
        # the logging and the early-return branches
        logger=LoggingConfig(
            log_to_wandb=True, wandb_log_frequency=2, eval_every_n_wandb_logs=1
        ),
        evaluator=user_evaluator,
        feature_sampling_window=2,
        n_eval_batches=1,
        # exercise the prefetch path and the evaluator's prefetcher-pause branch
        prefetch_llm_batches=2,
        exclude_special_tokens=True,
    )
    MultiSAETrainingRunner(cfg, override_model=ts_model, override_dataset=dataset).run()

    assert captured_wandb_logs, "expected wandb.log to be called"
    all_keys = {k for d in captured_wandb_logs for k in d}
    # train-step metrics are aggregated per SAE
    assert any(k.startswith("a/") for k in all_keys)
    assert any(k.startswith("b/") for k in all_keys)
    # the built-in evaluator runs run_evals per SAE (CE loss is eval-only)
    eval_log = next(
        d for d in captured_wandb_logs if "a/model_performance_preservation" in d
    )
    assert "ce_loss_score" in eval_log["a/model_performance_preservation"]
    assert "ce_loss_score" in eval_log["b/model_performance_preservation"]
    # the user evaluator's metric is merged in under each SAE's prefix
    assert "a/custom/batch_abs_mean" in all_keys
    assert "b/custom/batch_abs_mean" in all_keys
    # sparsity reset (feature_sampling_window=2) logs mean log10 feature sparsity
    assert "a/metrics/mean_log10_feature_sparsity" in all_keys


def test_MultiSAEEvaluator_user_evaluator_can_pull_more_batches_than_are_prefetched(
    ts_model: HookedTransformer, dataset: Dataset
):
    d_in = ts_model.cfg.d_model
    n_batches_per_sae = 3

    def user_evaluator(
        _sae: TrainingSAE[Any], data_view: Any, _scaler: Any
    ) -> dict[str, float]:
        batches = [next(data_view) for _ in range(n_batches_per_sae)]
        return {"custom/n_batches": float(len(batches))}

    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        evaluator=user_evaluator,
        n_eval_batches=1,
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    # run() does this before training, and run_evals needs each SAE's hook name
    runner._set_sae_metadata()
    # A queue of 1 holds fewer batches than the user evaluator pulls
    data_provider = PrefetchingIterator(
        runner.activations_store.get_multi_hook_data_loader(), prefetch=1
    )

    metrics: dict[str, Any] = {}

    def run_evaluator() -> None:
        metrics.update(
            runner.evaluator(
                saes=runner.saes,
                data_provider=data_provider,
                activation_scalers={name: ActivationScaler() for name in runner.saes},
                hook_names=cfg.hook_names_per_sae,
            )
        )

    # Run in a daemon thread so a deadlock fails the test instead of hanging it
    thread = threading.Thread(target=run_evaluator, daemon=True)
    thread.start()
    thread.join(timeout=60)

    assert not thread.is_alive(), "evaluator deadlocked on the paused prefetcher"
    assert metrics["a/custom/n_batches"] == n_batches_per_sae
    assert metrics["b/custom/n_batches"] == n_batches_per_sae
    assert "a/model_performance_preservation" in metrics


def test_MultiSAEEvaluator_runs_only_built_in_evals_without_a_user_evaluator(
    ts_model: HookedTransformer, dataset: Dataset
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        n_eval_batches=1,
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    runner._set_sae_metadata()
    data_provider = PrefetchingIterator(
        runner.activations_store.get_multi_hook_data_loader(), prefetch=1
    )

    metrics = runner.evaluator(
        saes=runner.saes,
        data_provider=data_provider,
        activation_scalers={name: ActivationScaler() for name in runner.saes},
        hook_names=cfg.hook_names_per_sae,
    )

    for name in ["a", "b"]:
        assert "ce_loss_score" in metrics[f"{name}/model_performance_preservation"]
    assert not any("custom" in k for k in metrics)


def test_multi_sae_runner_rejects_mismatched_override_saes(
    ts_model: HookedTransformer, dataset: Dataset
):
    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in), "b": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
    )
    # override_saes has an unknown key "c" and is missing "b"
    bad_override = {"a": StandardTrainingSAE(_std_sae_cfg(d_in))}
    with pytest.raises(ValueError, match="override_saes keys must match"):
        MultiSAETrainingRunner(
            cfg,
            override_model=ts_model,
            override_dataset=dataset,
            override_saes={**bad_override, "c": bad_override["a"]},
        )


def test_multi_sae_runner_saves_checkpoint_on_interruption(
    ts_model: HookedTransformer,
    dataset: Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def _interrupt(_self: MultiSAETrainer) -> dict[str, Any]:
        raise InterruptedException()

    monkeypatch.setattr(MultiSAETrainer, "fit", _interrupt)

    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
        checkpoint_path=str(tmp_path / "ckpt"),
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )
    with pytest.raises(InterruptedException):
        runner.run()

    assert cfg.checkpoint_path is not None
    saved = list(Path(cfg.checkpoint_path).glob("*/a/sae_weights.safetensors"))
    assert saved, "expected an interrupt checkpoint with the SAE's weights"


class _CompiledCallable:
    """Test stand-in for the callable that `torch.compile` returns for a function/method."""

    def __init__(self, fn: Any):
        self._sael_orig_fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._sael_orig_fn(*args, **kwargs)


def test_multi_sae_runner_compile_llm_compiles_run_with_cache(
    monkeypatch: pytest.MonkeyPatch, ts_model: HookedTransformer, dataset: Dataset
):
    # `torch.compile` only intercepts __call__; ActivationsStore and the
    # evaluator call `model.run_with_cache(...)`, so compile_llm replaces that
    # bound method (not the whole module). The store and evaluator share the
    # same model object, so they see the same compiled callable.
    monkeypatch.setattr(torch, "compile", lambda fn, **_: _CompiledCallable(fn))

    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
    )
    cfg.compile_llm = True
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )

    assert isinstance(runner.model.run_with_cache, _CompiledCallable)
    assert runner.activations_store.model is runner.model
    assert runner.evaluator.model is runner.model
    assert runner.activations_store.model.run_with_cache is runner.model.run_with_cache


def test_multi_sae_runner_no_compile_when_compile_llm_false(
    monkeypatch: pytest.MonkeyPatch, ts_model: HookedTransformer, dataset: Dataset
):
    compile_calls: list[Any] = []
    monkeypatch.setattr(
        torch, "compile", lambda fn, **_: compile_calls.append(fn) or fn
    )

    d_in = ts_model.cfg.d_model
    cfg = _build_cfg(
        saes={"a": _std_sae_cfg(d_in)},
        hook_names="blocks.0.hook_mlp_out",
    )
    runner = MultiSAETrainingRunner(
        cfg, override_model=ts_model, override_dataset=dataset
    )

    assert compile_calls == []
    assert runner.model is ts_model
    assert runner.activations_store.model is ts_model
    assert runner.evaluator.model is ts_model


def _train_multi_with_seed(dataset: Dataset, seed: int) -> dict[str, TrainingSAE[Any]]:
    cfg = _build_cfg(
        saes={
            "sae": StandardTrainingSAEConfig(
                d_in=64,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="none",
                dtype="float32",
                device="cpu",
            ),
        },
        hook_names="blocks.0.hook_mlp_out",
        training_tokens=32,
    )
    cfg.seed = seed
    return MultiSAETrainingRunner(cfg, override_dataset=dataset).run()


def test_multi_sae_runner_same_seed_gives_identical_saes(dataset: Dataset):
    first = _train_multi_with_seed(dataset, seed=7)["sae"]
    torch.manual_seed(1234)  # the runner must not depend on the RNG state it's handed
    second = _train_multi_with_seed(dataset, seed=7)["sae"]
    for name, param in first.state_dict().items():
        assert torch.equal(param, second.state_dict()[name]), name
