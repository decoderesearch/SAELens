from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from unittest.mock import patch

import pytest
import torch
import wandb
from datasets import Dataset
from safetensors.torch import load_file
from typing_extensions import override

from sae_lens import __version__
from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.config import (
    LanguageModelSAERunnerConfig,
    LoggingConfig,
    SAETrainerConfig,
)
from sae_lens.constants import SPARSITY_FILENAME
from sae_lens.llm_sae_training_runner import (
    LanguageModelSAETrainingRunner,
    LLMSaeEvaluator,
)
from sae_lens.saes.sae import TrainingSAE
from sae_lens.saes.standard_sae import StandardTrainingSAE, StandardTrainingSAEConfig
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.training.sae_trainer import (
    SAETrainer,
    TrainStepOutput,
    _log_feature_sparsity,
    _unwrap_item,
    _update_sae_lens_training_version,
)
from tests.helpers import (
    TINYSTORIES_MODEL,
    assert_close,
    assert_not_close,
    build_runner_cfg,
    build_sae_training_cfg,
    correlated_activations,
    load_model_cached,
    random_params,
)

if TYPE_CHECKING or has_hooked_transformer():
    from transformer_lens import HookedTransformer


@pytest.fixture
def cfg():
    return build_runner_cfg(d_in=64, d_sae=128)


@pytest.fixture
def model():
    return load_model_cached(TINYSTORIES_MODEL)


@pytest.fixture
def activation_store(
    model: HookedTransformer,
    cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
):
    return ActivationsStore.from_config(
        model, cfg, override_dataset=Dataset.from_list([{"text": "hello world"}] * 2000)
    )


@pytest.fixture
def training_sae(cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig]):
    return StandardTrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())


@pytest.fixture
def trainer(  # type: ignore
    cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
    model: HookedTransformer,
    training_sae: StandardTrainingSAE,
    activation_store: ActivationsStore,
):
    evaluator = LLMSaeEvaluator(
        model,
        activation_store,
        eval_batch_size_prompts=cfg.eval_batch_size_prompts,
        n_eval_batches=cfg.n_eval_batches,
        model_kwargs=cfg.model_kwargs,
    )
    return SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=training_sae,
        data_provider=activation_store,
        evaluator=evaluator,
    )


def modify_sae_output(
    sae: StandardTrainingSAE, modifier: Callable[[torch.Tensor], Any]
):
    """
    Helper to modify the output of the SAE forward pass for use in patching, for use in patch side_effect.
    We need real grads during training, so we can't just mock the whole forward pass directly.
    """

    def modified_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        output = TrainingSAE.forward(sae, *args, **kwargs)
        return modifier(output)

    return modified_forward


def test_train_step__reduces_loss_when_called_repeatedly_on_same_acts(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
) -> None:
    layer_acts = next(trainer.data_provider)

    # intentionally train on the same activations 5 times to ensure loss decreases
    train_outputs = [
        trainer._train_step(
            sae=trainer.sae,
            sae_in=layer_acts,
        )
        for _ in range(5)
    ]

    # ensure loss decreases with each training step
    for output, next_output in zip(train_outputs[:-1], train_outputs[1:]):
        assert output.loss > next_output.loss
    assert (
        trainer.n_frac_active_samples == 20
    )  # should increment each step by batch_size (5*4)


def test_train_step__output_looks_reasonable(trainer: SAETrainer[Any, Any]) -> None:
    layer_acts = next(trainer.data_provider)

    output = trainer._train_step(
        sae=trainer.sae,
        sae_in=layer_acts,
    )

    assert output.loss > 0
    # only hook_point_layer=0 acts should be passed to the SAE
    assert_close(output.sae_in, layer_acts)
    assert output.sae_out.shape == output.sae_in.shape
    assert output.feature_acts.shape == (4, 128)  # batch_size, d_sae
    # ghots grads shouldn't trigger until dead_feature_window, which hasn't been reached yet
    assert output.losses.get("ghost_grad_loss", 0) == 0
    assert trainer.n_frac_active_samples == 4
    assert trainer.act_freq_scores.sum() > 0  # at least SOME acts should have fired
    assert_close(
        trainer.act_freq_scores,
        (output.feature_acts.abs() > 0).float().sum(0),
    )


def test_train_step__sparsity_updates_based_on_feature_act_sparsity(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
) -> None:
    trainer._reset_running_sparsity_stats()
    layer_acts = next(trainer.data_provider)

    train_output = trainer._train_step(
        sae=trainer.sae,
        sae_in=layer_acts,
    )
    feature_acts = train_output.feature_acts

    # should increase by batch_size
    assert trainer.n_frac_active_samples == 4
    # add freq scores for all non-zero feature acts
    assert_close(
        trainer.act_freq_scores,
        (feature_acts > 0).float().sum(dim=0),
    )

    # check that features that just fired have n_forward_passes_since_fired = 0
    assert (
        trainer.n_forward_passes_since_fired[
            ((feature_acts > 0).float()[-1] == 1)
        ].max()
        == 0
    )
    assert train_output.feature_acts is feature_acts


def test_log_feature_sparsity__handles_zeroes_by_default_fp32() -> None:
    fp32_zeroes = torch.tensor([0], dtype=torch.float32)
    assert _log_feature_sparsity(fp32_zeroes).item() != float("-inf")


# TODO: currently doesn't work for fp16, we should address this
@pytest.mark.skip(reason="Currently doesn't work for fp16")
def test_log_feature_sparsity__handles_zeroes_by_default_fp16() -> None:
    fp16_zeroes = torch.tensor([0], dtype=torch.float16)
    assert _log_feature_sparsity(fp16_zeroes).item() != float("-inf")


@pytest.mark.parametrize("sparse_feature_acts", [True, False])
def test_build_train_step_log_dict(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
    sparse_feature_acts: bool,
) -> None:
    train_output = TrainStepOutput(
        sae_in=torch.tensor([[-1, 0], [0, 2], [1, 1]]).float(),
        sae_out=torch.tensor([[0, 0], [0, 2], [0.5, 1]]).float(),
        feature_acts=torch.tensor([[0, 0, 0, 1], [1, 0, 0, 1], [1, 0, 1, 1]]).float(),
        hidden_pre=torch.tensor([[-1, 0, 0, 1], [1, -1, 0, 1], [1, -1, 1, 1]]).float(),
        loss=torch.tensor(0.5),
        losses={
            "mse_loss": torch.tensor(0.25),
            "l1_loss": torch.tensor(0.1),
        },
        metrics={
            "topk_threshold": torch.tensor(0.5),
        },
    )
    if sparse_feature_acts:
        train_output.feature_acts = train_output.feature_acts.to_sparse_coo()

    # we're relying on the trainer only for some of the metrics here
    # we should more / less try to break this and push
    # everything through the train step output if we can.
    log_dict = trainer.build_train_step_log_dict(
        output=train_output, n_training_samples=123
    )
    expected = {
        "losses/mse_loss": 0.25,
        "losses/l1_loss": train_output.losses["l1_loss"].item(),
        "losses/overall_loss": 0.5,
        "metrics/explained_variance": 0.6875,
        "metrics/explained_variance_legacy": 0.75,
        "metrics/explained_variance_legacy_std": 0.25,
        "metrics/l0": 2.0,
        "sparsity/mean_passes_since_fired": trainer.n_forward_passes_since_fired.mean().item(),
        "sparsity/dead_features": trainer.dead_neurons.sum().item(),
        "details/current_learning_rate": 2e-4,
        "details/l1_coefficient": trainer.sae.cfg.l1_coefficient,
        "details/n_training_samples": 123,
        "metrics/topk_threshold": 0.5,
    }
    assert log_dict.keys() == expected.keys()
    assert log_dict == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_build_train_step_log_dict_explained_variance_with_low_precision_acts(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
    dtype: torch.dtype,
) -> None:
    # Every token has a centered squared norm of 100 * 768 = 76800, which
    # overflows float16, and an explained variance of 1 - 9 / 100 = 0.91,
    # which bfloat16 can't represent.
    sae_in = torch.tensor([-10, 10], dtype=dtype).repeat(64)[:, None].repeat(1, 768)
    train_output = TrainStepOutput(
        sae_in=sae_in,
        sae_out=sae_in + 3,
        feature_acts=torch.ones(128, 4),
        hidden_pre=torch.ones(128, 4),
        loss=torch.tensor(0.5),
        losses={},
    )

    log_dict = trainer.build_train_step_log_dict(
        output=train_output, n_training_samples=128
    )

    assert log_dict["metrics/explained_variance"] == pytest.approx(0.91)
    assert log_dict["metrics/explained_variance_legacy"] == pytest.approx(0.91)


def test_build_train_step_log_dict_callable_metrics(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
) -> None:
    train_output = TrainStepOutput(
        sae_in=torch.tensor([[-1, 0], [0, 2], [1, 1]]).float(),
        sae_out=torch.tensor([[0, 0], [0, 2], [0.5, 1]]).float(),
        feature_acts=torch.tensor([[0, 0, 0, 1], [1, 0, 0, 1], [1, 0, 1, 1]]).float(),
        hidden_pre=torch.tensor([[-1, 0, 0, 1], [1, -1, 0, 1], [1, -1, 1, 1]]).float(),
        loss=torch.tensor(0.5),
        losses={"mse_loss": torch.tensor(0.25)},
        metrics={
            "eager_metric": torch.tensor(1.5),
            "lazy_tensor_metric": lambda: torch.tensor(2.5),
            "lazy_float_metric": lambda: 3.5,
        },
    )

    log_dict = trainer.build_train_step_log_dict(
        output=train_output, n_training_samples=100
    )

    assert log_dict["metrics/eager_metric"] == pytest.approx(1.5)
    assert log_dict["metrics/lazy_tensor_metric"] == pytest.approx(2.5)
    assert log_dict["metrics/lazy_float_metric"] == pytest.approx(3.5)


def test_unwrap_item_handles_all_types() -> None:
    assert _unwrap_item(3.14) == pytest.approx(3.14)
    assert _unwrap_item(torch.tensor(2.5)) == pytest.approx(2.5)
    assert _unwrap_item(lambda: torch.tensor(1.5)) == pytest.approx(1.5)
    assert _unwrap_item(lambda: 0.75) == pytest.approx(0.75)


def test_train_sae_group_on_language_model__runs(
    ts_model: HookedTransformer,
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=20,
        context_size=8,
    )
    # just a tiny datast which will run quickly
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    sae = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae,
        data_provider=activation_store,
    ).fit()

    assert isinstance(sae, TrainingSAE)


def test_update_sae_lens_training_version_sets_the_current_version():
    cfg = build_runner_cfg(sae_lens_training_version="0.1.0")
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    _update_sae_lens_training_version(sae)
    assert sae.cfg.sae_lens_training_version == str(__version__)


def test_checkpoints_save_runner_cfg(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=100,  # Increased to ensure we hit checkpoints
        context_size=8,
        n_checkpoints=2,  # Explicitly request 2 checkpoints during training
        save_final_checkpoint=True,  # Enable final checkpoint
    )

    # Create a small dataset
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    runner = LanguageModelSAETrainingRunner(
        cfg, override_model=ts_model, override_sae=sae
    )
    runner.activations_store = activation_store

    trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae,
        data_provider=activation_store,
        save_checkpoint_fn=runner.save_checkpoint,
    )

    # Train the model - this should create checkpoints
    trainer.fit()
    checkpoint_cfg_paths = list(checkpoint_dir.glob("**/cfg.json"))
    checkpoint_runner_cfg_paths = list(checkpoint_dir.glob("**/runner_cfg.json"))
    # We should have exactly 3 checkpoints, including the final checkpoint:
    assert (
        len(checkpoint_cfg_paths) == 3
    ), f"Expected 3 sae cfg but got {len(checkpoint_cfg_paths)}"
    assert (
        len(checkpoint_runner_cfg_paths) == 3
    ), f"Expected 3 runner cfg but got {len(checkpoint_runner_cfg_paths)}"

    for checkpoint_cfg_path in checkpoint_cfg_paths:
        with open(checkpoint_cfg_path) as f:
            checkpoint_cfg = json.load(f)
        if checkpoint_cfg_path.parent.name.startswith("final_"):
            # the final checkpoint additionally records end-of-training stats
            assert checkpoint_cfg["metadata"].pop("l0") >= 0
            assert checkpoint_cfg["metadata"].pop("num_dead_features") == 0
        assert checkpoint_cfg == cfg.sae.to_dict()

    for checkpoint_runner_cfg_path in checkpoint_runner_cfg_paths:
        with open(checkpoint_runner_cfg_path) as f:
            runner_cfg = json.load(f)

        expected_cfg = cfg.to_dict()
        # seqpos_slice is a tuple when saved, but list when loaded. Just ignore it.
        del runner_cfg["seqpos_slice"]
        del expected_cfg["seqpos_slice"]
        assert runner_cfg == expected_cfg


@pytest.mark.usefixtures("captured_wandb_logs")
@pytest.mark.parametrize("log_to_wandb", [False, True])
def test_skips_saving_checkpoint_when_checkpoint_path_is_none(
    ts_model: HookedTransformer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log_to_wandb: bool,
):
    monkeypatch.chdir(tmp_path)
    cfg = build_runner_cfg(
        checkpoint_path=None,
        training_tokens=100,  # Increased to ensure we hit checkpoints
        context_size=8,
        n_checkpoints=2,  # Explicitly request 2 checkpoints during training
        save_final_checkpoint=True,  # Enable final checkpoint
        logger=LoggingConfig(log_to_wandb=log_to_wandb),
    )
    trainer_cfg = cfg.to_sae_trainer_config()

    assert trainer_cfg.checkpoint_path is None

    # Create a small dataset
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    runner = LanguageModelSAETrainingRunner(
        cfg, override_model=ts_model, override_sae=sae
    )
    runner.activations_store = activation_store

    trainer = SAETrainer(
        cfg=trainer_cfg,
        sae=sae,
        data_provider=activation_store,
        save_checkpoint_fn=runner.save_checkpoint,
    )

    # fit() reaches the checkpoint steps, but nothing should be saved locally.
    # With wandb on, checkpoints still go through a temp dir for the upload.
    trainer.fit()

    assert list(tmp_path.iterdir()) == []


def test_estimated_norm_scaling_factor_persistence(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    """Test that estimated_norm_scaling_factor is correctly persisted in intermediate checkpoints
    but not in the final checkpoint."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=100,  # Increased to ensure we hit checkpoints
        context_size=8,
        normalize_activations="expected_average_only_in",
        n_checkpoints=2,  # Explicitly request 2 checkpoints during training
        save_final_checkpoint=True,  # Enable final checkpoint
    )

    # Create a small dataset
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    runner = LanguageModelSAETrainingRunner(
        cfg, override_model=ts_model, override_sae=sae
    )
    runner.activations_store = activation_store

    trainer = SAETrainer(
        sae=sae,
        data_provider=activation_store,
        cfg=cfg.to_sae_trainer_config(),
        save_checkpoint_fn=runner.save_checkpoint,
    )

    # Train the model - this should create checkpoints
    trainer.fit()
    checkpoint_paths = list(checkpoint_dir.glob("**/activation_scaler.json"))
    # We should have exactly 3 checkpoints including the final checkpoint:
    assert (
        len(checkpoint_paths) == 3
    ), f"Expected 3 checkpoints but got {len(checkpoint_paths)}"
    during_checkpoints = []
    final_checkpoints = []
    for path in checkpoint_paths:
        with open(path) as f:
            data = json.load(f)
        if "final" in path.parent.name:
            final_checkpoints.append(data)
        else:
            during_checkpoints.append(data)

    assert (
        len(during_checkpoints) == 2
    ), f"Expected 2 other checkpoints but got {len(during_checkpoints)}"
    assert (
        len(final_checkpoints) == 1
    ), f"Expected 1 final checkpoint but got {len(final_checkpoints)}"
    during_checkpoint = during_checkpoints[0]
    final_checkpoint = final_checkpoints[0]

    # Check intermediate checkpoints have the scaling factor
    assert "scaling_factor" in during_checkpoint
    assert during_checkpoint["scaling_factor"] is not None

    # Final checkpoint should NOT have the scaling factor as it's been folded into the weights
    assert final_checkpoint.get("scaling_factor") is None


def test_SAETrainer_fit_with_covariance_whitening_folds_whitening_into_the_sae(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    checkpoint_dir = tmp_path / "checkpoints"
    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=100,
        context_size=8,
        normalize_activations="covariance_whitening",
        n_checkpoints=2,
        save_final_checkpoint=True,
    )
    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = StandardTrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    runner = LanguageModelSAETrainingRunner(
        cfg, override_model=ts_model, override_sae=sae
    )
    runner.activations_store = activation_store
    trainer = SAETrainer(
        sae=sae,
        data_provider=activation_store,
        cfg=cfg.to_sae_trainer_config(),
        save_checkpoint_fn=runner.save_checkpoint,
    )

    trainer.fit()

    # intermediate checkpoints carry the whitening, the final one has it folded in
    whitening_paths = sorted(checkpoint_dir.glob("**/activation_whitening.safetensors"))
    assert len(whitening_paths) == 2
    assert all("final" not in path.parent.name for path in whitening_paths)
    assert trainer.activation_scaler.whitening is None
    assert sae.cfg.normalize_activations == "none"
    with open(next(checkpoint_dir.glob("final_*/cfg.json"))) as f:
        assert json.load(f)["normalize_activations"] == "none"


@pytest.mark.parametrize(
    "normalize_activations", ["expected_average_only_in", "covariance_whitening"]
)
def test_SAETrainer_fit_keeps_activation_scaler_loaded_from_checkpoint(
    tmp_path: Path, normalize_activations: str
):
    cfg = build_runner_cfg(
        normalize_activations=normalize_activations,
        training_tokens=32,
        train_batch_size_tokens=16,
    )
    trainer_cfg = cfg.to_sae_trainer_config()
    trainer_cfg.n_batches_for_norm_estimate = 2
    d_in = cfg.sae.d_in

    trainer = SAETrainer(
        sae=StandardTrainingSAE(cfg.sae),
        data_provider=correlated_activations(d_in, batch_size=16),
        cfg=trainer_cfg,
    )
    scaler = trainer.activation_scaler
    if normalize_activations == "expected_average_only_in":
        scaler.estimate_scaling_factor(
            d_in=d_in,
            data_provider=correlated_activations(d_in, batch_size=16),
            n_batches_for_norm_estimate=2,
        )
    else:
        scaler.estimate_whitening(
            d_in=d_in,
            data_provider=correlated_activations(d_in, batch_size=16),
            n_batches_for_norm_estimate=2,
        )
    # pretend training already finished, so the resumed fit only folds the statistics
    trainer.n_training_samples = trainer_cfg.total_training_samples
    trainer.save_trainer_state(tmp_path)

    sae = StandardTrainingSAE(cfg.sae)
    random_params(sae)
    expected = copy.deepcopy(sae)
    if scaler.scaling_factor is not None:
        expected.fold_activation_norm_scaling_factor(scaler.scaling_factor)
    else:
        assert scaler.whitening is not None
        expected.fold_activation_whitening(
            mean=scaler.whitening.mean,
            whitening_matrix=scaler.whitening.matrix,
            unwhitening_matrix=scaler.whitening.inverse_matrix,
        )

    # the resumed trainer sees a different activation distribution, so a
    # re-estimate would fold different statistics than the checkpointed ones
    resumed = SAETrainer(
        sae=sae,
        data_provider=correlated_activations(d_in, batch_size=16),
        cfg=trainer_cfg,
    )
    resumed.load_trainer_state(tmp_path)
    resumed.fit()

    assert sae.cfg.normalize_activations == "none"
    assert_close(sae.W_enc, expected.W_enc)
    assert_close(sae.b_dec, expected.b_dec)


def test_SAETrainer_fit_resumed_from_checkpoint_only_saves_remaining_checkpoints(
    tmp_path: Path,
):
    d_in = 8

    def build_trainer(
        checkpoint_path: Path,
    ) -> SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig]:
        return SAETrainer(
            cfg=SAETrainerConfig(
                total_training_samples=100,
                train_batch_size_samples=5,
                lr_end=3e-5,
                n_checkpoints=4,
                checkpoint_path=str(checkpoint_path),
            ),
            sae=StandardTrainingSAE(StandardTrainingSAEConfig(d_in=d_in, d_sae=16)),
            data_provider=correlated_activations(d_in, batch_size=5),
        )

    build_trainer(tmp_path / "full").fit()
    assert sorted(path.name for path in (tmp_path / "full").iterdir()) == [
        "25",
        "45",
        "65",
        "85",
    ]

    resumed = build_trainer(tmp_path / "resumed")
    resumed.load_trainer_state(tmp_path / "full" / "65")
    resumed.fit()

    assert [path.name for path in (tmp_path / "resumed").iterdir()] == ["85"]


@pytest.mark.parametrize(
    ("n_checkpoints", "checkpoint_step"),
    [(2, 4), (4, 5), (1, 6)],
    ids=["before-boundary", "at-boundary", "after-boundary"],
)
def test_fit_resumes_mid_training_checkpoint_with_identical_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_checkpoints: int,
    checkpoint_step: int,
) -> None:
    d_in, batch_size, window, total_steps = 4, 4, 5, 10
    total_samples = total_steps * batch_size
    batches = torch.randn(total_steps, batch_size, d_in)
    initial_sae = StandardTrainingSAE(
        StandardTrainingSAEConfig(d_in=d_in, d_sae=8, l1_warm_up_steps=8)
    )
    random_params(initial_sae)

    def build_trainer(
        name: str, start_step: int = 0
    ) -> SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig]:
        return SAETrainer(
            cfg=SAETrainerConfig(
                total_training_samples=total_samples,
                train_batch_size_samples=batch_size,
                device="cpu",
                lr_end=3e-5,
                lr_scheduler_name="cosineannealing",
                feature_sampling_window=window,
                dead_feature_window=2,
                n_checkpoints=n_checkpoints,
                checkpoint_path=str(tmp_path / name),
                save_final_checkpoint=True,
                logger=LoggingConfig(
                    log_to_wandb=True,
                    wandb_log_frequency=2,
                    eval_every_n_wandb_logs=2,
                ),
            ),
            sae=copy.deepcopy(initial_sae),
            data_provider=iter(batches[start_step:]),
            evaluator=lambda sae, *_: {"eval/encoder_norm": sae.W_enc.norm().item()},
        )

    def serialize_histograms(metrics: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value.to_json() if isinstance(value, wandb.Histogram) else value
            for key, value in metrics.items()
        }

    logs: list[tuple[int, dict[str, Any]]] = []

    def record_log(metrics: dict[str, Any], step: int) -> None:
        logs.append((step, serialize_histograms(metrics)))

    monkeypatch.setattr(wandb, "log", record_log)
    monkeypatch.setattr(LoggingConfig, "log", lambda *_args, **_kwargs: None)
    continuous = build_trainer("continuous")
    continuous.fit()
    train_log_steps = [
        step for step, log in logs if "details/n_training_samples" in log
    ]
    assert train_log_steps == [1, 3, 5, 7, 9]
    assert [step for step, log in logs if "eval/encoder_norm" in log] == [3, 7]
    expected_logs = [(step, log) for step, log in logs if step >= checkpoint_step]
    logs.clear()

    checkpoint = tmp_path / "continuous" / str(checkpoint_step * batch_size)
    resumed = build_trainer("resumed", start_step=checkpoint_step)
    resumed.sae.load_weights_from_checkpoint(checkpoint)
    resumed.load_trainer_state(checkpoint)
    restored_steps = resumed.n_training_steps
    resumed.fit()

    assert resumed.n_frac_active_samples == continuous.n_frac_active_samples
    assert resumed.n_frac_active_samples == window * batch_size
    assert restored_steps == checkpoint_step
    assert resumed.n_training_steps == continuous.n_training_steps == total_steps
    assert resumed.n_training_samples == continuous.n_training_samples == total_samples
    assert torch.equal(resumed.act_freq_scores, continuous.act_freq_scores)
    assert torch.equal(
        resumed.n_forward_passes_since_fired, continuous.n_forward_passes_since_fired
    )
    assert resumed.sae.cfg.metadata.l0 == continuous.sae.cfg.metadata.l0
    assert (
        resumed.sae.cfg.metadata.num_dead_features
        == continuous.sae.cfg.metadata.num_dead_features
    )
    expected_sparsity_log = serialize_histograms(continuous.full_sparsity_window_log())
    assert expected_sparsity_log
    assert (
        serialize_histograms(resumed.full_sparsity_window_log())
        == expected_sparsity_log
    )
    assert logs == expected_logs
    final_checkpoint = f"final_{total_samples}"
    assert torch.equal(
        load_file(tmp_path / "resumed" / final_checkpoint / SPARSITY_FILENAME)[
            "sparsity"
        ],
        load_file(tmp_path / "continuous" / final_checkpoint / SPARSITY_FILENAME)[
            "sparsity"
        ],
    )
    torch.testing.assert_close(
        resumed.sae.state_dict(), continuous.sae.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed.optimizer.state_dict(),
        continuous.optimizer.state_dict(),
        rtol=0,
        atol=0,
    )
    assert resumed.lr_scheduler.state_dict() == continuous.lr_scheduler.state_dict()
    assert resumed.coefficient_schedulers["l1"].state_dict() == (
        continuous.coefficient_schedulers["l1"].state_dict()
    )


def test_sae_trainer_saves_final_checkpoint_when_enabled(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    """Test that SAETrainer saves final checkpoint when save_final_checkpoint is True."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=20,
        context_size=8,
        save_final_checkpoint=True,  # Enable final checkpoint
    )

    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())

    trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae,
        data_provider=activation_store,
    )

    trainer.fit()

    # Check that final checkpoint was saved
    final_checkpoint_dir = checkpoint_dir / "final_20"
    assert final_checkpoint_dir.exists()
    assert (final_checkpoint_dir / "sae_weights.safetensors").exists()
    assert (final_checkpoint_dir / "cfg.json").exists()
    assert (final_checkpoint_dir / "sparsity.safetensors").exists()

    # fit() records end-of-training stats in the metadata before saving
    with open(final_checkpoint_dir / "cfg.json") as f:
        saved_metadata = json.load(f)["metadata"]
    assert saved_metadata["l0"] == pytest.approx(trainer.feature_sparsity.sum().item())
    assert saved_metadata["num_dead_features"] == trainer.dead_neurons.sum().item()


def test_set_final_sae_metadata_records_l0_and_num_dead_features(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
) -> None:
    d_sae = trainer.sae.cfg.d_sae
    trainer.act_freq_scores = torch.zeros(d_sae)
    trainer.act_freq_scores[:3] = torch.tensor([4.0, 2.0, 2.0])
    trainer.n_frac_active_samples = 4
    trainer.n_forward_passes_since_fired = torch.zeros(d_sae)
    trainer.n_forward_passes_since_fired[:2] = trainer.cfg.dead_feature_window + 1

    trainer.set_final_sae_metadata()

    # firing probabilities are (1.0, 0.5, 0.5), so the mean l0 is 2.0
    assert trainer.sae.cfg.metadata.l0 == pytest.approx(2.0)
    assert trainer.sae.cfg.metadata.num_dead_features == 2


def test_set_final_sae_metadata_skips_when_no_samples_seen(
    trainer: SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig],
) -> None:
    trainer.n_frac_active_samples = 0

    trainer.set_final_sae_metadata()

    # an empty sparsity window would make l0 a NaN, so nothing is recorded
    assert trainer.sae.cfg.metadata.l0 is None
    assert trainer.sae.cfg.metadata.num_dead_features is None


class FixedSparsityTrainingSAE(StandardTrainingSAE):
    """
    Fires exactly `n_active` latents per sample, chosen at random and ignoring
    the input entirely. The final latent is excluded, so it never fires.
    """

    n_active = 3

    @override
    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, hidden_pre = super().encode_with_hidden_pre(x)
        firing_latents = torch.rand(*hidden_pre.shape[:-1], self.cfg.d_sae - 1).topk(
            self.n_active, dim=-1
        )
        mask = torch.zeros_like(hidden_pre).scatter(-1, firing_latents.indices, 1.0)
        # +1 keeps the fired latents nonzero while still passing grads to W_enc
        feature_acts = mask * (hidden_pre.abs() + 1.0)
        return feature_acts, hidden_pre


def test_fit_records_l0_and_dead_latents_matching_actual_sae_firing() -> None:
    d_in = 4
    d_sae = 10
    batch_size = 32
    n_steps = 10
    sae = FixedSparsityTrainingSAE(build_sae_training_cfg(d_in=d_in, d_sae=d_sae))
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=batch_size * n_steps,
            train_batch_size_samples=batch_size,
            lr_end=1e-4,
            # low enough that the never-firing latent shows up as dead
            dead_feature_window=n_steps // 2,
            # don't reset the sparsity window partway through training
            feature_sampling_window=n_steps * 2,
        ),
        sae=sae,
        data_provider=iter(lambda: torch.randn(batch_size, d_in), None),
    )

    trainer.fit()

    assert sae.cfg.metadata.l0 == pytest.approx(FixedSparsityTrainingSAE.n_active)
    assert sae.cfg.metadata.num_dead_features == 1
    # the dead latent is the excluded one, not a latent that got unlucky
    assert trainer.dead_neurons.nonzero().flatten().tolist() == [d_sae - 1]


def test_fit_sparsity_windows_each_cover_feature_sampling_window_steps() -> None:
    d_in = 4
    d_sae = 10
    batch_size = 32
    window = 5
    n_windows = 3
    sae = StandardTrainingSAE(build_sae_training_cfg(d_in=d_in, d_sae=d_sae))
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=batch_size * window * n_windows,
            train_batch_size_samples=batch_size,
            lr_end=1e-4,
            feature_sampling_window=window,
        ),
        sae=sae,
        data_provider=iter(lambda: torch.randn(batch_size, d_in), None),
    )
    window_sizes: list[int] = []
    reset_stats = trainer._reset_running_sparsity_stats

    def record_window_and_reset() -> None:
        window_sizes.append(trainer.n_frac_active_samples)
        reset_stats()

    with patch.object(
        trainer,
        "_reset_running_sparsity_stats",
        side_effect=record_window_and_reset,
    ):
        trainer.fit()

    assert window_sizes == [batch_size * window] * (n_windows - 1)
    # the sparsity saved with the final SAE covers the full last window,
    # not just the final step
    assert trainer.n_frac_active_samples == batch_size * window


@pytest.mark.parametrize(
    ("n_extra_steps", "n_final_window_steps"),
    [
        (0, 5),  # training ends on a full window, which must still be logged
        (2, 2),  # the partial last window is too noisy to log
    ],
)
def test_fit_logs_every_full_sparsity_window_to_wandb_once(
    monkeypatch: pytest.MonkeyPatch,
    n_extra_steps: int,
    n_final_window_steps: int,
) -> None:
    d_in = 4
    batch_size = 32
    window = 5
    n_windows = 3
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=batch_size * (window * n_windows + n_extra_steps),
            train_batch_size_samples=batch_size,
            lr_end=1e-4,
            feature_sampling_window=window,
            logger=LoggingConfig(log_to_wandb=True),
        ),
        sae=StandardTrainingSAE(build_sae_training_cfg(d_in=d_in, d_sae=10)),
        data_provider=iter(lambda: torch.randn(batch_size, d_in), None),
    )
    sparsity_log_steps: list[int] = []

    def record_sparsity_log(log_dict: dict[str, Any], step: int) -> None:
        if "plots/feature_density_line_chart" in log_dict:
            sparsity_log_steps.append(step)

    monkeypatch.setattr("wandb.log", record_sparsity_log)
    trainer.fit()

    assert sparsity_log_steps == [window, 2 * window, 3 * window]
    # logging the last window must not reset the stats saved with the final SAE
    assert trainer.n_frac_active_samples == batch_size * n_final_window_steps


def test_sae_trainer_skips_final_checkpoint_when_disabled(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    """Test that SAETrainer skips final checkpoint when save_final_checkpoint is False."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=20,
        context_size=8,
        save_final_checkpoint=False,  # Disable final checkpoint
    )

    dataset = Dataset.from_list([{"text": "hello world"}] * 100)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())

    trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae,
        data_provider=activation_store,
    )

    trainer.fit()

    # Check that final checkpoint was NOT saved
    final_checkpoint_dir = checkpoint_dir / "final_20"
    assert not final_checkpoint_dir.exists()


def test_SAETrainer_save_and_load_from_checkpoint(
    ts_model: HookedTransformer,
    tmp_path: Path,
):
    checkpoint_dir = tmp_path / "checkpoints"
    cfg = build_runner_cfg(
        checkpoint_path=str(checkpoint_dir),
        training_tokens=20,
        context_size=8,
        save_final_checkpoint=False,  # Disable final checkpoint
    )

    dataset = Dataset.from_list([{"text": "hello world"}] * 1000)
    activation_store = ActivationsStore.from_config(
        ts_model, cfg, override_dataset=dataset
    )
    sae1 = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    sae2 = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())

    trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae1,
        data_provider=activation_store,
    )

    for param in sae1.parameters():
        param.grad = torch.randn_like(param)
    trainer.optimizer.step()

    trainer.n_training_steps = 17
    trainer.n_training_samples = 170
    trainer.activation_scaler.scaling_factor = 1.0
    trainer.act_freq_scores = torch.tensor([1.0, 2.0, 3.0])
    trainer.n_forward_passes_since_fired = torch.tensor([1.0, 2.0, 3.0])
    trainer.n_frac_active_samples = 170

    for _ in range(17):
        trainer.coefficient_schedulers["l1"].step()

    trainer.save_trainer_state(checkpoint_dir)

    new_trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae2,
        data_provider=activation_store,
    )
    new_trainer.load_trainer_state(checkpoint_dir)

    assert new_trainer.n_training_steps == trainer.n_training_steps
    assert new_trainer.n_training_samples == trainer.n_training_samples
    assert (
        new_trainer.activation_scaler.scaling_factor
        == trainer.activation_scaler.scaling_factor
    )
    assert torch.allclose(new_trainer.act_freq_scores, trainer.act_freq_scores)
    assert torch.allclose(
        new_trainer.n_forward_passes_since_fired, trainer.n_forward_passes_since_fired
    )
    assert new_trainer.n_frac_active_samples == trainer.n_frac_active_samples
    assert new_trainer.started_fine_tuning == trainer.started_fine_tuning
    assert (
        new_trainer.coefficient_schedulers["l1"].current_step
        == trainer.coefficient_schedulers["l1"].current_step
    )

    # compare optimizer state dicts
    old_state = trainer.optimizer.state_dict()
    new_state = new_trainer.optimizer.state_dict()
    assert old_state.keys() == new_state.keys()
    for key in old_state:
        if isinstance(old_state[key], dict):
            assert old_state[key].keys() == new_state[key].keys()
            for param_key in old_state[key]:
                old_val = old_state[key][param_key]
                new_val = new_state[key][param_key]
                if isinstance(old_val, dict):
                    assert old_val.keys() == new_val.keys()
                    for nested_key in old_val:
                        if torch.is_tensor(old_val[nested_key]):
                            assert torch.allclose(
                                old_val[nested_key], new_val[nested_key]
                            )
                        else:
                            assert old_val[nested_key] == new_val[nested_key]
                elif torch.is_tensor(old_val):
                    assert torch.allclose(old_val, new_val)
                else:
                    assert old_val == new_val
        elif torch.is_tensor(old_state[key]):
            assert torch.allclose(old_state[key], new_state[key])
        else:
            assert old_state[key] == new_state[key]


def _build_trainer_for_checkpointing(
    ts_model: HookedTransformer, checkpoint_dir: Path
) -> SAETrainer[StandardTrainingSAE, StandardTrainingSAEConfig]:
    cfg = build_runner_cfg(checkpoint_path=str(checkpoint_dir), context_size=8)
    activation_store = ActivationsStore.from_config(
        ts_model,
        cfg,
        override_dataset=Dataset.from_list([{"text": "hello world"}] * 100),
    )
    return SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=StandardTrainingSAE.from_dict(cfg.get_training_sae_cfg_dict()),
        data_provider=activation_store,
    )


def test_load_trainer_state_reads_the_checkpoint_onto_the_configured_device(
    ts_model: HookedTransformer,
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    trainer = _build_trainer_for_checkpointing(ts_model, checkpoint_dir)
    trainer.save_trainer_state(checkpoint_dir)

    new_trainer = _build_trainer_for_checkpointing(ts_model, checkpoint_dir)
    with patch.object(torch, "load", wraps=torch.load) as load_spy:
        new_trainer.load_trainer_state(checkpoint_dir)

    assert load_spy.call_args is not None
    assert load_spy.call_args.kwargs.get("map_location") == new_trainer.cfg.device


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="Needs a second device to write the checkpoint from.",
)
def test_load_trainer_state_moves_an_accelerator_checkpoint_onto_cpu(
    ts_model: HookedTransformer,
    tmp_path: Path,
) -> None:
    accelerator = "cuda:0" if torch.cuda.is_available() else "mps"
    checkpoint_dir = tmp_path / "checkpoints"

    trainer = _build_trainer_for_checkpointing(ts_model, checkpoint_dir)
    trainer.act_freq_scores = torch.tensor([1.0, 2.0, 3.0], device=accelerator)
    trainer.n_forward_passes_since_fired = torch.tensor(
        [1.0, 2.0, 3.0], device=accelerator
    )
    trainer.save_trainer_state(checkpoint_dir)

    new_trainer = _build_trainer_for_checkpointing(ts_model, checkpoint_dir)
    new_trainer.load_trainer_state(checkpoint_dir)

    assert new_trainer.act_freq_scores.device.type == "cpu"
    assert new_trainer.n_forward_passes_since_fired.device.type == "cpu"


def test_sae_trainer_fit_logs_train_eval_and_sparsity_metrics_to_wandb(
    model: HookedTransformer,
    captured_wandb_logs: list[dict[str, Any]],
) -> None:
    cfg = build_runner_cfg(
        d_in=64,
        d_sae=128,
        training_tokens=16,  # 4 steps at train_batch_size_tokens=4
        n_eval_batches=1,
        feature_sampling_window=2,
        logger=LoggingConfig(
            log_to_wandb=True, wandb_log_frequency=1, eval_every_n_wandb_logs=1
        ),
    )
    store = ActivationsStore.from_config(
        model,
        cfg,
        override_dataset=Dataset.from_list([{"text": "hello world"}] * 2000),
    )
    sae = StandardTrainingSAE(cfg.sae)
    evaluator = LLMSaeEvaluator(
        model,
        store,
        eval_batch_size_prompts=cfg.eval_batch_size_prompts,
        n_eval_batches=cfg.n_eval_batches,
        model_kwargs=cfg.model_kwargs,
    )
    trainer = SAETrainer(
        cfg=cfg.to_sae_trainer_config(),
        sae=sae,
        data_provider=store,
        evaluator=evaluator,
    )
    trainer.fit()

    assert captured_wandb_logs, "expected wandb.log to be called"
    all_keys = {k for d in captured_wandb_logs for k in d}
    # _log_train_step / build_train_step_log_dict
    assert "losses/overall_loss" in all_keys
    # _run_and_log_evals merges the evaluator output (ce loss is eval-only)
    assert "model_performance_preservation" in all_keys
    # the feature_sampling_window=2 sparsity reset emits its own log dict
    assert "metrics/mean_log10_feature_sparsity" in all_keys


@pytest.mark.parametrize("autocast", [True, False])
def test_train_step_updates_params_and_reduces_loss_with_autocast(
    autocast: bool,
) -> None:
    d_in, d_sae, batch_size = 8, 16, 32
    sae = StandardTrainingSAE(build_sae_training_cfg(d_in=d_in, d_sae=d_sae))
    trainer = SAETrainer(
        cfg=SAETrainerConfig(
            total_training_samples=batch_size,
            train_batch_size_samples=batch_size,
            lr_end=1e-4,
            autocast=autocast,
        ),
        sae=sae,
        data_provider=iter(lambda: torch.randn(batch_size, d_in), None),
    )
    before = sae.W_enc.detach().clone()

    acts = torch.randn(batch_size, d_in)
    losses = [
        trainer._train_step(sae=sae, sae_in=acts).loss.item()  # noqa: SLF001
        for _ in range(5)
    ]

    assert losses[-1] < losses[0]
    assert_not_close(sae.W_enc.detach(), before)
