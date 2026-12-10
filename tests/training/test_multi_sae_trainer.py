from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
import wandb
from datasets import Dataset
from safetensors.torch import load_file
from tqdm.auto import tqdm

from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.config import LoggingConfig, SAETrainerConfig
from sae_lens.constants import SPARSITY_FILENAME
from sae_lens.saes.sae import TrainingSAE
from sae_lens.saes.standard_sae import StandardTrainingSAE, StandardTrainingSAEConfig
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.training.multi_sae_trainer import MultiSAETrainer
from sae_lens.training.sae_trainer import SAETrainer, SaveCheckpointFn
from tests.helpers import (
    TINYSTORIES_MODEL,
    assert_close,
    load_model_cached,
    random_params,
)

if TYPE_CHECKING or has_hooked_transformer():
    from transformer_lens import HookedTransformer


@pytest.fixture
def ts_model() -> HookedTransformer:
    return load_model_cached(TINYSTORIES_MODEL)


@pytest.fixture
def dataset() -> Dataset:
    return Dataset.from_list(
        [{"text": f"row {i} the quick brown fox jumps"} for i in range(200)]
    )


def _common_store_kwargs(dataset: Dataset) -> dict[str, Any]:
    return dict(
        dataset=dataset,
        streaming=False,
        context_size=8,
        n_sequences_in_buffer=2,
        total_training_tokens=10_000,
        store_batch_size_prompts=4,
        train_batch_size_tokens=4,
        prepend_bos=True,
        normalize_activations="none",
        device=torch.device("cpu"),
        dtype="float32",
        seqpos_slice=(None,),
        activations_mixing_fraction=0.0,
    )


def _make_sae(d_in: int) -> StandardTrainingSAE:
    cfg = StandardTrainingSAEConfig(
        d_in=d_in,
        d_sae=32,
        l1_coefficient=1e-3,
        decoder_init_norm=0.1,
        normalize_activations="none",
        dtype="float32",
        device="cpu",
    )
    sae = StandardTrainingSAE(cfg)
    random_params(sae)
    return sae


def _trainer_cfg(total_samples: int) -> SAETrainerConfig:
    return SAETrainerConfig(
        total_training_samples=total_samples,
        train_batch_size_samples=4,
        lr=1e-3,
        lr_end=1e-4,
        device="cpu",
        n_checkpoints=0,
        save_final_checkpoint=False,
        logger=LoggingConfig(log_to_wandb=False),
        n_batches_for_norm_estimate=2,
    )


def test_multi_sae_trainer_matches_two_independent_single_trainers(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook_a = "blocks.0.hook_resid_pre"
    hook_b = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    n_steps = 5
    common = _common_store_kwargs(dataset)

    sae_a_proto = _make_sae(d_in)
    sae_b_proto = _make_sae(d_in)
    sae_a_single = copy.deepcopy(sae_a_proto)
    sae_b_single = copy.deepcopy(sae_b_proto)
    sae_a_multi = copy.deepcopy(sae_a_proto)
    sae_b_multi = copy.deepcopy(sae_b_proto)

    cfg = _trainer_cfg(total_samples=n_steps * 4)

    store_a = ActivationsStore(
        model=ts_model, hook_name=hook_a, hook_head_index=None, d_in=d_in, **common
    )
    store_b = ActivationsStore(
        model=ts_model, hook_name=hook_b, hook_head_index=None, d_in=d_in, **common
    )
    trainer_a = SAETrainer(cfg=cfg, sae=sae_a_single, data_provider=store_a)
    trainer_b = SAETrainer(cfg=cfg, sae=sae_b_single, data_provider=store_b)
    trainer_a.fit()
    trainer_b.fit()

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook_a, hook_b],
        hook_d_ins={hook_a: d_in, hook_b: d_in},
        **common,
    )
    multi_trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": sae_a_multi, "b": sae_b_multi},
        hook_names={"a": hook_a, "b": hook_b},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    multi_trainer.fit()

    for p_single, p_multi in zip(
        sae_a_single.parameters(), sae_a_multi.parameters(), strict=True
    ):
        assert_close(p_single, p_multi)
    for p_single, p_multi in zip(
        sae_b_single.parameters(), sae_b_multi.parameters(), strict=True
    ):
        assert_close(p_single, p_multi)

    # Optimizer state should also match.
    opt_single = trainer_a.optimizer.state_dict()["state"]
    opt_multi = multi_trainer.trainers["a"].optimizer.state_dict()["state"]
    for pid in opt_single:
        for key, val in opt_single[pid].items():
            mv = opt_multi[pid][key]
            if torch.is_tensor(val):
                assert_close(val, mv)
            else:
                assert val == mv

    # Counters mirror correctly.
    assert multi_trainer.n_training_samples == trainer_a.n_training_samples
    assert multi_trainer.n_training_steps == trainer_a.n_training_steps


def test_multi_sae_trainer_two_saes_at_same_hook_train_independently(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    n_steps = 4
    common = _common_store_kwargs(dataset)

    sae_a = _make_sae(d_in)
    sae_b = _make_sae(d_in)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    multi_trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=n_steps * 4),
        saes={"a": sae_a, "b": sae_b},
        hook_names={"a": hook, "b": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    multi_trainer.fit()

    # SAEs have independent params. They received the same activations but
    # had different starting weights, so should still differ.
    a_params = list(sae_a.parameters())
    b_params = list(sae_b.parameters())
    differs = any(
        not torch.allclose(a, b) for a, b in zip(a_params, b_params, strict=True)
    )
    assert differs, "two SAEs at same hook collapsed to identical weights"


def test_multi_sae_trainer_runs_with_normalize_activations(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)

    cfg_a = StandardTrainingSAEConfig(
        d_in=d_in,
        d_sae=32,
        l1_coefficient=1e-3,
        decoder_init_norm=0.1,
        normalize_activations="expected_average_only_in",
        dtype="float32",
        device="cpu",
    )
    sae = StandardTrainingSAE(cfg_a)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    multi_trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=4 * 4),
        saes={"a": sae},
        hook_names={"a": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    multi_trainer.fit()

    # After training, the scaling factor should be folded back to None.
    assert multi_trainer.trainers["a"].activation_scaler.scaling_factor is None


def test_multi_sae_trainer_folds_covariance_whitening_into_the_sae(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)

    sae = StandardTrainingSAE(
        StandardTrainingSAEConfig(
            d_in=d_in,
            d_sae=32,
            l1_coefficient=1e-3,
            decoder_init_norm=0.1,
            normalize_activations="covariance_whitening",
            dtype="float32",
            device="cpu",
        )
    )
    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    multi_trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=4 * 4),
        saes={"a": sae},
        hook_names={"a": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    multi_trainer.fit()

    assert multi_trainer.trainers["a"].activation_scaler.whitening is None
    assert sae.cfg.normalize_activations == "none"


def test_multi_sae_trainer_fit_keeps_whitening_loaded_from_checkpoint(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)
    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    cfg = _trainer_cfg(total_samples=4 * 4)
    cfg.checkpoint_path = str(tmp_path / "ckpt")

    def make_sae() -> StandardTrainingSAE:
        return StandardTrainingSAE(
            StandardTrainingSAEConfig(
                d_in=d_in,
                d_sae=32,
                l1_coefficient=1e-3,
                decoder_init_norm=0.1,
                normalize_activations="covariance_whitening",
                device="cpu",
            )
        )

    def make_trainer(sae: StandardTrainingSAE) -> MultiSAETrainer:
        return MultiSAETrainer(
            cfg=cfg,
            saes={"a": sae},
            hook_names={"a": hook},
            data_provider=multi_store.get_multi_hook_data_loader(),
        )

    trainer = make_trainer(make_sae())
    scaler = trainer.trainers["a"].activation_scaler
    scaler.estimate_whitening(
        d_in=d_in,
        data_provider=(
            batch[hook] for batch in multi_store.get_multi_hook_data_loader()
        ),
        n_batches_for_norm_estimate=2,
    )
    assert scaler.whitening is not None
    # pretend training already finished, so the resumed fit only folds the whitening
    trainer.trainers["a"].n_training_samples = cfg.total_training_samples
    trainer.save_checkpoint(checkpoint_name="ckpt0")

    fresh_sae = make_sae()
    fresh_trainer = make_trainer(fresh_sae)
    fresh_trainer.load_checkpoint(tmp_path / "ckpt" / "ckpt0")
    expected = copy.deepcopy(fresh_sae)
    expected.fold_activation_whitening(
        mean=scaler.whitening.mean,
        whitening_matrix=scaler.whitening.matrix,
        unwhitening_matrix=scaler.whitening.inverse_matrix,
    )

    fresh_trainer.fit()

    assert fresh_sae.cfg.normalize_activations == "none"
    assert_close(fresh_sae.W_enc, expected.W_enc)
    assert_close(fresh_sae.b_dec, expected.b_dec)


def test_multi_sae_trainer_save_and_load_round_trip(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    hook_a = "blocks.0.hook_resid_pre"
    hook_b = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)

    sae_a = _make_sae(d_in)
    sae_b = _make_sae(d_in)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook_a, hook_b],
        hook_d_ins={hook_a: d_in, hook_b: d_in},
        **common,
    )

    cfg = _trainer_cfg(total_samples=4 * 4)
    cfg.checkpoint_path = str(tmp_path / "ckpt")

    trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": sae_a, "b": sae_b},
        hook_names={"a": hook_a, "b": hook_b},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    # Run a few real steps so optimizer/sparsity state is non-trivial.
    trainer.fit()
    saved_a_w_enc = sae_a.W_enc.clone()
    saved_b_w_enc = sae_b.W_enc.clone()
    saved_n_samples = trainer.n_training_samples

    trainer.save_checkpoint(checkpoint_name="ckpt0")
    checkpoint_dir = tmp_path / "ckpt" / "ckpt0"
    assert (checkpoint_dir / "a" / "sae_weights.safetensors").exists()
    assert (checkpoint_dir / "b" / "sae_weights.safetensors").exists()
    assert (checkpoint_dir / "a" / "trainer_state.pt").exists()
    assert (checkpoint_dir / "b" / "trainer_state.pt").exists()

    # Build a fresh trainer with new SAEs, load checkpoint, verify state restored.
    fresh_a = _make_sae(d_in)
    fresh_b = _make_sae(d_in)
    fresh_trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": fresh_a, "b": fresh_b},
        hook_names={"a": hook_a, "b": hook_b},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    fresh_trainer.load_checkpoint(checkpoint_dir)

    assert_close(fresh_a.W_enc, saved_a_w_enc)
    assert_close(fresh_b.W_enc, saved_b_w_enc)
    assert fresh_trainer.n_training_samples == saved_n_samples


def test_multi_sae_trainer_fit_resumed_from_checkpoint_only_saves_remaining_checkpoints(
    tmp_path: Path,
):
    d_in = 8

    def activations() -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield {"hook": torch.randn(4, d_in)}

    def build_trainer(checkpoint_path: Path) -> MultiSAETrainer:
        cfg = _trainer_cfg(total_samples=20 * 4)
        cfg.checkpoint_path = str(checkpoint_path)
        cfg.n_checkpoints = 4
        return MultiSAETrainer(
            cfg=cfg,
            saes={"a": _make_sae(d_in)},
            hook_names={"a": "hook"},
            data_provider=activations(),
        )

    build_trainer(tmp_path / "full").fit()
    assert sorted(path.name for path in (tmp_path / "full").iterdir()) == [
        "20",
        "36",
        "52",
        "68",
    ]

    resumed = build_trainer(tmp_path / "resumed")
    resumed.load_checkpoint(tmp_path / "full" / "52")
    resumed.fit()

    assert [path.name for path in (tmp_path / "resumed").iterdir()] == ["68"]


@pytest.mark.parametrize(
    ("checkpoint_steps", "n_checkpoints"),
    [
        pytest.param(4, 2, id="mid-window"),
        pytest.param(5, 4, id="window-boundary"),
        pytest.param(6, 1, id="after-window-boundary"),
    ],
)
def test_multi_sae_trainer_resume_matches_uninterrupted_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_steps: int,
    n_checkpoints: int,
) -> None:
    d_in = 8
    batch_size = 4
    window = 5
    total_steps = 2 * window
    total_samples = total_steps * batch_size
    hook_names = {"a": "hook_a", "b": "hook_b"}
    batches = [
        {hook: torch.randn(batch_size, d_in) for hook in hook_names.values()}
        for _ in range(total_steps)
    ]

    def serialize_histograms(metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value.to_json() if isinstance(value, wandb.Histogram) else value
            for key, value in metrics.items()
        }

    logs: list[tuple[int, dict[str, Any]]] = []

    def record_log(metrics: dict[str, Any], step: int) -> None:
        logs.append((step, serialize_histograms(metrics)))

    def evaluate(
        saes: dict[str, TrainingSAE[Any]], *_args: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        return {"eval/encoder_norm": saes["a"].W_enc.norm().item()}

    monkeypatch.setattr(wandb, "log", record_log)
    monkeypatch.setattr(LoggingConfig, "log", lambda *_args, **_kwargs: None)

    def build_trainer(
        start_step: int,
        checkpoint_path: Path,
        save_checkpoint_fn: SaveCheckpointFn | None = None,
    ) -> MultiSAETrainer:
        cfg = _trainer_cfg(total_samples=total_samples)
        cfg.feature_sampling_window = window
        cfg.dead_feature_window = 2
        cfg.lr_scheduler_name = "cosineannealing"
        cfg.checkpoint_path = str(checkpoint_path)
        cfg.n_checkpoints = n_checkpoints
        cfg.save_final_checkpoint = True
        cfg.logger = LoggingConfig(
            log_to_wandb=True, wandb_log_frequency=2, eval_every_n_wandb_logs=2
        )
        saes: dict[str, TrainingSAE[StandardTrainingSAEConfig]] = {
            name: _make_sae(d_in) for name in hook_names
        }
        for sae in saes.values():
            sae.cfg.l1_warm_up_steps = 8
        return MultiSAETrainer(
            cfg=cfg,
            saes=saes,
            hook_names=hook_names,
            data_provider=iter(batches[start_step:]),
            evaluator=evaluate,
            save_checkpoint_fn=save_checkpoint_fn,
        )

    def training_counts(trainer: MultiSAETrainer) -> list[tuple[int, int]]:
        counts = [(trainer.n_training_steps, trainer.n_training_samples)]
        counts.extend(
            (child.n_training_steps, child.n_training_samples)
            for child in trainer.trainers.values()
        )
        return counts

    saved_counts: dict[str, list[tuple[int, int]]] = {}

    def record_checkpoint(checkpoint_path: Path | None) -> None:
        assert checkpoint_path is not None
        saved_counts[checkpoint_path.name] = training_counts(continuous)

    continuous = build_trainer(0, tmp_path / "continuous", record_checkpoint)
    continuous.fit()
    train_log_steps = [
        step for step, log in logs if "details/n_training_samples" in log
    ]
    assert train_log_steps == [1, 3, 5, 7, 9]
    assert [step for step, log in logs if "eval/encoder_norm" in log] == [3, 7]
    expected_logs = [(step, log) for step, log in logs if step >= checkpoint_steps]
    logs.clear()

    resumed = build_trainer(checkpoint_steps, tmp_path / "resumed")
    checkpoint_samples = checkpoint_steps * batch_size
    checkpoint_name = str(checkpoint_samples)
    resumed.load_checkpoint(tmp_path / "continuous" / checkpoint_name)
    loaded_counts = training_counts(resumed)
    resumed.fit()

    for name, expected in continuous.trainers.items():
        actual = resumed.trainers[name]
        assert actual.n_frac_active_samples == expected.n_frac_active_samples
        assert actual.n_frac_active_samples == window * batch_size
        assert torch.equal(actual.act_freq_scores, expected.act_freq_scores)
        assert torch.equal(
            actual.n_forward_passes_since_fired,
            expected.n_forward_passes_since_fired,
        )
        assert actual.sae.cfg.metadata.l0 == expected.sae.cfg.metadata.l0
        assert (
            actual.sae.cfg.metadata.num_dead_features
            == expected.sae.cfg.metadata.num_dead_features
        )
        expected_sparsity_log = serialize_histograms(
            expected.full_sparsity_window_log()
        )
        assert expected_sparsity_log
        assert (
            serialize_histograms(actual.full_sparsity_window_log())
            == expected_sparsity_log
        )
        torch.testing.assert_close(
            actual.sae.state_dict(), expected.sae.state_dict(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual.optimizer.state_dict(),
            expected.optimizer.state_dict(),
            rtol=0,
            atol=0,
        )
        assert actual.lr_scheduler.state_dict() == expected.lr_scheduler.state_dict()
        assert actual.coefficient_schedulers["l1"].state_dict() == (
            expected.coefficient_schedulers["l1"].state_dict()
        )
        sparsity_path = Path(f"final_{total_samples}") / name / SPARSITY_FILENAME
        torch.testing.assert_close(
            load_file(tmp_path / "resumed" / sparsity_path),
            load_file(tmp_path / "continuous" / sparsity_path),
            rtol=0,
            atol=0,
        )

    n_trainers = len(hook_names) + 1
    assert loaded_counts == [(checkpoint_steps, checkpoint_samples)] * n_trainers
    assert saved_counts[checkpoint_name] == loaded_counts
    final_counts = [(total_steps, total_samples)] * n_trainers
    assert training_counts(resumed) == training_counts(continuous) == final_counts
    assert logs == expected_logs


def test_multi_sae_trainer_load_checkpoint_errors_on_missing_sae_subdir(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **_common_store_kwargs(dataset),
    )
    trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=4),
        saes={"a": _make_sae(d_in), "b": _make_sae(d_in)},
        hook_names={"a": hook, "b": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    # the directory exists but has no per-SAE subdirectories
    (tmp_path / "empty_ckpt").mkdir()
    with pytest.raises(FileNotFoundError, match="missing per-SAE subdirectories"):
        trainer.load_checkpoint(tmp_path / "empty_ckpt")


def test_multi_sae_trainer_update_pbar_refreshes_on_interval(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **_common_store_kwargs(dataset),
    )
    trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=4),
        saes={"a": _make_sae(d_in)},
        hook_names={"a": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    multi_batch = next(trainer.data_provider)
    step_outputs = {"a": trainer.trainers["a"].step(multi_batch[hook])}

    pbar = tqdm(total=1000)
    trainer.n_training_steps = 100  # a multiple of the 100-step refresh interval
    trainer._update_pbar(step_outputs, pbar)  # type: ignore[reportPrivateUsage]
    assert pbar.desc.startswith("100|")
    pbar.close()


def test_multi_sae_trainer_validates_hook_keys(ts_model: HookedTransformer):
    cfg = _trainer_cfg(total_samples=4)
    sae = _make_sae(ts_model.cfg.d_model)
    with pytest.raises(ValueError, match="identical keys"):
        MultiSAETrainer(
            cfg=cfg,
            saes={"a": sae},
            hook_names={"b": "blocks.0.hook_mlp_out"},
            data_provider=iter(()),  # type: ignore[arg-type]
        )


def test_multi_sae_trainer_per_sae_loss_decreases_over_training(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)

    sae_a = _make_sae(d_in)
    sae_b = _make_sae(d_in)
    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=4),  # 1 step
        saes={"a": sae_a, "b": sae_b},
        hook_names={"a": hook, "b": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    # Pull one batch and step both SAEs on the same activations 5 times.
    multi_batch = next(trainer.data_provider)
    same_input = multi_batch[hook]
    losses_a: list[float] = []
    losses_b: list[float] = []
    for _ in range(5):
        out_a = trainer.trainers["a"].step(same_input.clone())
        out_b = trainer.trainers["b"].step(same_input.clone())
        losses_a.append(out_a.loss.item())
        losses_b.append(out_b.loss.item())
    for prev, nxt in zip(losses_a[:-1], losses_a[1:]):
        assert nxt < prev
    for prev, nxt in zip(losses_b[:-1], losses_b[1:]):
        assert nxt < prev


def test_multi_sae_trainer_writes_n_checkpoints_during_fit(
    ts_model: HookedTransformer, dataset: Dataset, tmp_path: Path
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)
    sae_a = _make_sae(d_in)
    sae_b = _make_sae(d_in)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    cfg = _trainer_cfg(total_samples=12 * 4)  # 12 steps
    cfg.checkpoint_path = str(tmp_path / "ckpts")
    cfg.n_checkpoints = 2
    cfg.save_final_checkpoint = True

    trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": sae_a, "b": sae_b},
        hook_names={"a": hook, "b": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    trainer.fit()

    base = Path(cfg.checkpoint_path)
    sae_weight_files = list(base.glob("**/sae_weights.safetensors"))
    # 2 intermediate + 1 final = 3 checkpoint dirs, each with 2 SAEs
    assert (
        len(sae_weight_files) == 3 * 2
    ), f"expected 6 sae_weights files (3 ckpts × 2 SAEs), got {len(sae_weight_files)}"


def test_multi_sae_trainer_skips_checkpoints_when_path_none_and_no_wandb(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)
    sae_a = _make_sae(d_in)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    cfg = _trainer_cfg(total_samples=4 * 4)
    cfg.checkpoint_path = None
    cfg.n_checkpoints = 2
    cfg.save_final_checkpoint = True

    received_paths: list[Any] = []

    def save_fn(checkpoint_path: Any) -> None:
        received_paths.append(checkpoint_path)

    trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": sae_a},
        hook_names={"a": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
        save_checkpoint_fn=save_fn,
    )
    trainer.fit()
    # save_checkpoint should have been invoked but each call passes path=None
    assert all(p is None for p in received_paths)
    assert len(received_paths) >= 1  # at least the final-checkpoint call


def test_multi_sae_trainer_logs_every_full_sparsity_window_to_wandb_once(
    monkeypatch: pytest.MonkeyPatch,
):
    d_in = 4
    batch_size = 4
    window = 5
    n_windows = 3
    cfg = _trainer_cfg(total_samples=batch_size * window * n_windows)
    cfg.feature_sampling_window = window
    cfg.logger = LoggingConfig(log_to_wandb=True)
    trainer = MultiSAETrainer(
        cfg=cfg,
        saes={"a": _make_sae(d_in), "b": _make_sae(d_in)},
        hook_names={"a": "hook", "b": "hook"},
        data_provider=iter(lambda: {"hook": torch.randn(batch_size, d_in)}, None),
    )
    sparsity_log_steps: list[int] = []

    def record_sparsity_log(log_dict: dict[str, Any], step: int) -> None:
        if "a/plots/feature_density_line_chart" in log_dict:
            assert "b/plots/feature_density_line_chart" in log_dict
            sparsity_log_steps.append(step)

    monkeypatch.setattr("wandb.log", record_sparsity_log)
    trainer.fit()

    # training ends on a full window, which must still be logged
    assert sparsity_log_steps == [window, 2 * window, 3 * window]
    # logging the last window must not reset the stats saved with the final SAEs
    for sae_trainer in trainer.trainers.values():
        assert sae_trainer.n_frac_active_samples == batch_size * window


def test_multi_sae_trainer_advances_counters_in_lockstep(
    ts_model: HookedTransformer, dataset: Dataset
):
    hook = "blocks.0.hook_mlp_out"
    d_in = ts_model.cfg.d_model
    common = _common_store_kwargs(dataset)
    sae_a = _make_sae(d_in)
    sae_b = _make_sae(d_in)

    multi_store = ActivationsStore.from_config_multi_hook(
        model=ts_model,
        hook_names=[hook],
        hook_d_ins={hook: d_in},
        **common,
    )
    trainer = MultiSAETrainer(
        cfg=_trainer_cfg(total_samples=8 * 4),
        saes={"a": sae_a, "b": sae_b},
        hook_names={"a": hook, "b": hook},
        data_provider=multi_store.get_multi_hook_data_loader(),
    )
    trainer.fit()
    assert trainer.trainers["a"].n_training_steps == trainer.n_training_steps
    assert trainer.trainers["b"].n_training_steps == trainer.n_training_steps
    assert trainer.trainers["a"].n_training_samples == trainer.n_training_samples
    assert trainer.trainers["b"].n_training_samples == trainer.n_training_samples
