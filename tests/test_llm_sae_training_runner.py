from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from sae_lens import __version__
from sae_lens.analysis.compat import has_hooked_transformer
from sae_lens.config import LanguageModelSAERunnerConfig
from sae_lens.constants import (
    ACTIVATIONS_STORE_STATE_FILENAME,
    SAE_WEIGHTS_FILENAME,
    TRAINER_STATE_FILENAME,
)
from sae_lens.llm_sae_training_runner import (
    LanguageModelSAETrainingRunner,
    LLMSaeEvaluator,
    _parse_cfg_args,
    _run_cli,
)
from sae_lens.saes.gated_sae import GatedTrainingSAEConfig
from sae_lens.saes.jumprelu_sae import JumpReLUTrainingSAEConfig
from sae_lens.saes.sae import SAE, TrainingSAE
from sae_lens.saes.standard_sae import StandardTrainingSAEConfig
from sae_lens.saes.topk_sae import TopKTrainingSAEConfig
from sae_lens.training._interruption import InterruptedException
from sae_lens.training.activation_scaler import ActivationScaler
from sae_lens.training.activations_store import ActivationsStore
from sae_lens.training.prefetch import PrefetchingIterator
from sae_lens.training.sae_trainer import SAETrainer
from sae_lens.transformer_lens_compat import HookedRootModule
from tests.helpers import (
    ALL_TRAINING_ARCHITECTURES,
    NEEL_NANDA_C4_10K_DATASET,
    TINYSTORIES_MODEL,
    assert_close,
    build_runner_cfg_for_arch,
    load_model_copy,
)

if TYPE_CHECKING or has_hooked_transformer():
    from transformer_lens import HookedTransformer


@pytest.mark.parametrize("architecture", ALL_TRAINING_ARCHITECTURES)
def test_LanguageModelSAETrainingRunner_runs_and_saves_all_architectures(
    architecture: str, tmp_path: Path, ts_model: HookedTransformer
):
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture=architecture,
        checkpoint_path=str(tmp_path),
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        model_batch_size=1,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        n_checkpoints=0,
        exclude_special_tokens=True,
        save_final_checkpoint=True,  # Enable final checkpoint for this test
        output_path=str(tmp_path / "test_output"),
        n_batches_for_norm_estimate=100,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)
    sae = runner.run()

    assert sae.cfg.architecture() == architecture
    sae_cfg_dict = sae.cfg.to_dict()
    sae_cfg_dict.pop("metadata")  # metadata should be set by the llm runner
    original_cfg_dict = cfg.sae.to_dict()
    original_cfg_dict.pop("metadata")  # metadata should be set by the llm runner
    assert sae_cfg_dict == original_cfg_dict

    assert sae.cfg.metadata.dataset_path == NEEL_NANDA_C4_10K_DATASET
    assert sae.cfg.metadata.hook_name == "blocks.0.hook_resid_post"
    assert sae.cfg.metadata.model_name == TINYSTORIES_MODEL
    assert sae.cfg.metadata.model_class_name == "HookedTransformer"
    assert sae.cfg.metadata.hook_head_index is None
    assert sae.cfg.metadata.model_from_pretrained_kwargs == {
        "center_writing_weights": False
    }
    assert sae.cfg.metadata.prepend_bos is True
    assert sae.cfg.metadata.exclude_special_tokens is True
    assert sae.cfg.metadata.sae_lens_version == __version__
    assert sae.cfg.metadata.sae_lens_training_version == __version__
    assert sae.cfg.metadata.training_architecture == architecture
    assert (
        sae.cfg.metadata.training_architecture_details
        == cfg.sae.get_training_architecture_details()
    )
    assert 0 <= sae.cfg.metadata["l0"] <= sae.cfg.d_sae
    # far fewer steps have run than the 1000-step dead feature window
    assert sae.cfg.metadata["num_dead_features"] == 0

    assert (tmp_path / "final_100").exists()
    loaded_sae = TrainingSAE.load_from_disk(tmp_path / "final_100")

    # json turns tuples into lists, so just dump and load the metadata to make things consistent
    original_metadata_dict = json.loads(json.dumps(sae.cfg.metadata.__dict__))
    assert loaded_sae.cfg.architecture() == architecture
    assert loaded_sae.cfg.d_in == sae.cfg.d_in
    assert loaded_sae.cfg.d_sae == sae.cfg.d_sae
    assert loaded_sae.cfg.dtype == sae.cfg.dtype
    assert loaded_sae.cfg.device == sae.cfg.device
    assert loaded_sae.cfg.apply_b_dec_to_input == sae.cfg.apply_b_dec_to_input
    assert loaded_sae.cfg.metadata.__dict__ == original_metadata_dict

    # compare the saved inference SAE as well
    output_sae = SAE.load_from_disk(tmp_path / "test_output")

    if architecture in {"batchtopk", "matryoshka_batchtopk"}:
        assert output_sae.cfg.architecture() == "jumprelu"
    elif architecture == "batchtopk_bsf":
        assert output_sae.cfg.architecture() == "jumprelu_bsf"
    else:
        assert output_sae.cfg.architecture() == architecture
    assert output_sae.cfg.d_in == sae.cfg.d_in
    assert output_sae.cfg.d_sae == sae.cfg.d_sae
    assert output_sae.cfg.dtype == sae.cfg.dtype
    assert output_sae.cfg.device == sae.cfg.device
    assert output_sae.cfg.apply_b_dec_to_input == sae.cfg.apply_b_dec_to_input
    assert output_sae.cfg.metadata.__dict__ == original_metadata_dict

    with open(tmp_path / "test_output" / "runner_cfg.json") as f:
        runner_cfg = json.load(f)
    # json turns tuples into lists, so just dump and load the metadata to make things consistent
    assert runner_cfg == json.loads(json.dumps(cfg.to_dict()))


def test_LanguageModelSAETrainingRunner_trains_on_unprocessed_transformer_bridge_activations(
    tmp_path: Path,
):
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        checkpoint_path=str(tmp_path),
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        model_batch_size=1,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.1.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        model_class_name="TransformerBridge",
        n_checkpoints=0,
        output_path=str(tmp_path / "test_output"),
        n_batches_for_norm_estimate=10,
    )
    runner = LanguageModelSAETrainingRunner(cfg)

    tokens = runner.activations_store.get_batch_tokens()
    acts = runner.activations_store.get_activations(tokens)
    hf_model = AutoModelForCausalLM.from_pretrained("roneneldan/TinyStories-1M")
    hf_hidden_states = hf_model(tokens, output_hidden_states=True).hidden_states
    assert_close(acts, hf_hidden_states[2], atol=1e-5)

    sae = runner.run()

    assert sae.cfg.metadata.model_class_name == "TransformerBridge"
    assert sae.cfg.metadata.model_from_pretrained_kwargs == {}
    loaded_sae = SAE.load_from_disk(tmp_path / "test_output")
    assert_close(loaded_sae.W_dec, sae.W_dec)


@pytest.mark.parametrize("prefetch_llm_batches", [True, 2])
def test_LanguageModelSAETrainingRunner_runs_with_prefetch_llm_batches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ts_model: HookedTransformer,
    prefetch_llm_batches: bool | int,
):
    prefetchers: list[PrefetchingIterator[Any]] = []
    original_init = PrefetchingIterator.__init__

    def init_and_record(self: PrefetchingIterator[Any], *args: Any, **kwargs: Any):
        original_init(self, *args, **kwargs)
        prefetchers.append(self)

    monkeypatch.setattr(PrefetchingIterator, "__init__", init_and_record)

    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        checkpoint_path=str(tmp_path),
        training_tokens=64,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        n_checkpoints=0,
        save_final_checkpoint=False,
        n_batches_for_norm_estimate=10,
        prefetch_llm_batches=prefetch_llm_batches,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)
    sae = runner.run()
    assert sae.cfg.architecture() == "standard"
    # the runner must stop the prefetch thread so it doesn't hold the
    # activations store and buffered batches alive after training
    assert len(prefetchers) == 1
    assert not prefetchers[0]._thread.is_alive()


def test_LanguageModelSAETrainingRunner_restores_the_activations_store_before_prefetching_when_resuming(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ts_model: HookedTransformer,
):
    dataset = Dataset.from_list(
        [{"text": f"the quick brown fox {i} jumps over"} for i in range(200)]
    )

    def build_cfg(**kwargs: Any) -> LanguageModelSAERunnerConfig[Any]:
        return build_runner_cfg_for_arch(
            d_in=64,
            d_sae=128,
            architecture="standard",
            store_batch_size_prompts=2,
            train_batch_size_tokens=4,
            context_size=8,
            n_sequences_in_buffer=2,
            hook_name="blocks.0.hook_resid_post",
            model_name=TINYSTORIES_MODEL,
            n_checkpoints=0,
            **kwargs,
        )

    first_cfg = build_cfg(
        checkpoint_path=str(tmp_path), training_tokens=64, save_final_checkpoint=True
    )
    LanguageModelSAETrainingRunner(
        first_cfg, override_model=ts_model, override_dataset=dataset
    ).run()
    checkpoint_path = next(tmp_path.glob("final_*"))
    n_dataset_processed = load_file(checkpoint_path / ACTIVATIONS_STORE_STATE_FILENAME)[
        "n_dataset_processed"
    ].item()
    assert n_dataset_processed > 0

    resume_cfg = build_cfg(training_tokens=128, prefetch_llm_batches=True)
    resume_cfg.resume_from_checkpoint = str(checkpoint_path)
    runner = LanguageModelSAETrainingRunner(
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


class _CompiledCallable:
    """Test stand-in for the callable that `torch.compile` returns for a function/method."""

    def __init__(self, fn: Any):
        self._sael_orig_fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._sael_orig_fn(*args, **kwargs)


def test_LanguageModelSAETrainingRunner_compile_llm_compiles_run_with_cache(
    monkeypatch: pytest.MonkeyPatch, ts_model: HookedTransformer
):
    # `torch.compile` only intercepts __call__; ActivationsStore and the
    # evaluator call `model.run_with_cache(...)`, so compile_llm replaces that
    # bound method (not the whole module). The store and evaluator share the
    # same model object, so they see the same compiled callable.
    monkeypatch.setattr(torch, "compile", lambda fn, **_: _CompiledCallable(fn))

    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        training_tokens=4,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        compile_llm=True,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)

    assert isinstance(runner.model.run_with_cache, _CompiledCallable)
    assert runner.activations_store.model is runner.model
    assert runner.evaluator.model is runner.model
    assert runner.activations_store.model.run_with_cache is runner.model.run_with_cache


def test_LanguageModelSAETrainingRunner_no_compile_when_compile_llm_false(
    monkeypatch: pytest.MonkeyPatch, ts_model: HookedTransformer
):
    compile_calls: list[Any] = []
    monkeypatch.setattr(
        torch, "compile", lambda fn, **_: compile_calls.append(fn) or fn
    )

    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        training_tokens=4,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        compile_llm=False,
        compile_sae=False,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)

    assert compile_calls == []
    assert runner.model is ts_model
    assert runner.activations_store.model is ts_model
    assert runner.evaluator.model is ts_model


def test_parse_cfg_args_raises_system_exit_on_empty_args():
    with pytest.raises(SystemExit):
        _parse_cfg_args([])


def test_parse_cfg_args_shows_architecture_in_help(capfd: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        _parse_cfg_args(["--help"])
    out = capfd.readouterr().out
    assert "--architecture" in out
    for architecture in ALL_TRAINING_ARCHITECTURES:
        assert architecture in out


def test_parse_cfg_args_raises_exception_on_invalid_args():
    with pytest.raises((SystemExit, Exception)):
        _parse_cfg_args(["--invalid-argument", "value"])


def test_parse_cfg_args_works_with_basic_arguments():
    args = [
        "--model_name",
        "gpt2",
        "--dataset_path",
        "test_dataset",
        "--d_in",
        "768",
        "--d_sae",
        "1536",
        "--hook_name",
        "blocks.0.hook_resid_post",
        "--context_size",
        "128",
        "--training_tokens",
        "1000000",
    ]
    cfg = _parse_cfg_args(args)
    assert isinstance(cfg, LanguageModelSAERunnerConfig)
    assert cfg.model_name == "gpt2"
    assert cfg.dataset_path == "test_dataset"
    assert cfg.hook_name == "blocks.0.hook_resid_post"
    assert cfg.context_size == 128
    assert cfg.training_tokens == 1000000
    assert cfg.sae.d_in == 768
    assert cfg.sae.d_sae == 1536
    assert cfg.sae.architecture() == "standard"
    assert isinstance(cfg.sae, StandardTrainingSAEConfig)
    assert cfg.sae.l1_coefficient == 1.0  # default value
    assert cfg.sae.lp_norm == 1.0  # default value
    assert cfg.sae.l1_warm_up_steps == 0  # default value
    assert cfg.resume_from_checkpoint is None


def test_parse_cfg_args_selects_gated_architecture():
    args = [
        "--architecture",
        "gated",
        "--model_name",
        "gpt2",
        "--dataset_path",
        "test_dataset",
        "--d_in",
        "768",
        "--d_sae",
        "1536",
        "--hook_name",
        "blocks.0.hook_resid_post",
        "--l1_coefficient",
        "0.5",
        "--l1_warm_up_steps",
        "1000",
    ]
    cfg = _parse_cfg_args(args)
    assert isinstance(cfg, LanguageModelSAERunnerConfig)
    assert cfg.model_name == "gpt2"
    assert cfg.dataset_path == "test_dataset"
    assert cfg.hook_name == "blocks.0.hook_resid_post"
    assert cfg.sae.d_in == 768
    assert cfg.sae.d_sae == 1536
    assert cfg.sae.architecture() == "gated"
    assert isinstance(cfg.sae, GatedTrainingSAEConfig)
    assert cfg.sae.l1_coefficient == 0.5
    assert cfg.sae.l1_warm_up_steps == 1000
    assert cfg.resume_from_checkpoint is None


def test_parse_cfg_args_selects_topk_architecture():
    args = [
        "--architecture",
        "topk",
        "--model_name",
        "gpt2",
        "--dataset_path",
        "test_dataset",
        "--d_in",
        "768",
        "--d_sae",
        "1536",
        "--hook_name",
        "blocks.0.hook_resid_post",
        "--k",
        "50",
    ]
    cfg = _parse_cfg_args(args)
    assert isinstance(cfg, LanguageModelSAERunnerConfig)
    assert cfg.model_name == "gpt2"
    assert cfg.dataset_path == "test_dataset"
    assert cfg.hook_name == "blocks.0.hook_resid_post"
    assert cfg.sae.d_in == 768
    assert cfg.sae.d_sae == 1536
    assert cfg.sae.architecture() == "topk"
    assert isinstance(cfg.sae, TopKTrainingSAEConfig)
    assert cfg.sae.k == 50
    assert cfg.resume_from_checkpoint is None


def test_parse_cfg_args_selects_standard_architecture_with_specific_options():
    args = [
        "--architecture",
        "standard",
        "--model_name",
        "gpt2",
        "--dataset_path",
        "test_dataset",
        "--d_in",
        "768",
        "--d_sae",
        "1536",
        "--hook_name",
        "blocks.0.hook_resid_post",
        "--l1_coefficient",
        "0.8",
        "--lp_norm",
        "1.5",
        "--l1_warm_up_steps",
        "2000",
        "--resume_from_checkpoint",
        "test_checkpoint",
    ]
    cfg = _parse_cfg_args(args)
    assert isinstance(cfg, LanguageModelSAERunnerConfig)
    assert cfg.model_name == "gpt2"
    assert cfg.dataset_path == "test_dataset"
    assert cfg.hook_name == "blocks.0.hook_resid_post"
    assert cfg.sae.d_in == 768
    assert cfg.sae.d_sae == 1536
    assert cfg.sae.architecture() == "standard"
    assert isinstance(cfg.sae, StandardTrainingSAEConfig)
    assert cfg.sae.l1_coefficient == 0.8
    assert cfg.sae.lp_norm == 1.5
    assert cfg.sae.l1_warm_up_steps == 2000
    assert cfg.resume_from_checkpoint == "test_checkpoint"


def test_parse_cfg_args_selects_jumprelu_architecture():
    args = [
        "--architecture",
        "jumprelu",
        "--model_name",
        "gpt2",
        "--dataset_path",
        "test_dataset",
        "--d_in",
        "768",
        "--d_sae",
        "1536",
        "--hook_name",
        "blocks.0.hook_resid_post",
        "--jumprelu_init_threshold",
        "0.002",
        "--jumprelu_bandwidth",
        "0.0005",
        "--l0_coefficient",
        "0.3",
        "--l0_warm_up_steps",
        "500",
        "--resume_from_checkpoint",
        "test_checkpoint",
    ]
    cfg = _parse_cfg_args(args)
    assert isinstance(cfg, LanguageModelSAERunnerConfig)
    assert cfg.model_name == "gpt2"
    assert cfg.dataset_path == "test_dataset"
    assert cfg.hook_name == "blocks.0.hook_resid_post"
    assert cfg.sae.d_in == 768
    assert cfg.sae.d_sae == 1536
    assert cfg.sae.architecture() == "jumprelu"
    assert isinstance(cfg.sae, JumpReLUTrainingSAEConfig)
    assert cfg.sae.jumprelu_init_threshold == 0.002
    assert cfg.sae.jumprelu_bandwidth == 0.0005
    assert cfg.sae.l0_coefficient == 0.3
    assert cfg.sae.l0_warm_up_steps == 500
    assert cfg.resume_from_checkpoint == "test_checkpoint"


class TestLLMSaeEvaluator:
    """Test suite for LLMSaeEvaluator class."""

    @pytest.fixture
    def cfg(self) -> LanguageModelSAERunnerConfig[Any]:
        return build_runner_cfg_for_arch(
            d_in=64,
            d_sae=128,
            architecture="standard",
            training_tokens=100,
            store_batch_size_prompts=2,
            train_batch_size_tokens=4,
            model_batch_size=1,
            context_size=10,
            n_sequences_in_buffer=2,
            dataset_path=NEEL_NANDA_C4_10K_DATASET,
            hook_name="blocks.0.hook_resid_post",
            model_name=TINYSTORIES_MODEL,
            exclude_special_tokens=True,
        )

    @pytest.fixture
    def activation_store(
        self, ts_model: HookedTransformer, cfg: LanguageModelSAERunnerConfig[Any]
    ) -> ActivationsStore:
        return ActivationsStore.from_config(ts_model, cfg)

    @pytest.fixture
    def training_sae(self, cfg: LanguageModelSAERunnerConfig[Any]) -> TrainingSAE[Any]:
        return TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())

    @pytest.fixture
    def evaluator(
        self,
        ts_model: HookedTransformer,
        activation_store: ActivationsStore,
    ) -> LLMSaeEvaluator[Any]:
        return LLMSaeEvaluator(
            model=ts_model,
            activations_store=activation_store,
            eval_batch_size_prompts=2,
            n_eval_batches=1,
            model_kwargs={},
        )

    def test_llm_sae_evaluator_returns_metrics(
        self,
        evaluator: LLMSaeEvaluator[Any],
        training_sae: TrainingSAE[Any],
        activation_store: ActivationsStore,
    ):
        activation_scaler = ActivationScaler()

        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        assert isinstance(metrics, dict)
        assert len(metrics) > 0

        # Should contain some evaluation metrics
        metric_keys = set(metrics.keys())
        expected_keys = {
            "model_performance_preservation",
            "reconstruction_quality",
            "shrinkage",
            "sparsity",
            "token_stats",
        }
        assert metric_keys == expected_keys

    def test_llm_sae_evaluator_filters_training_metrics(
        self,
        evaluator: LLMSaeEvaluator[Any],
        training_sae: TrainingSAE[Any],
        activation_store: ActivationsStore,
    ):
        activation_scaler = ActivationScaler()

        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        # These metrics should be filtered out
        filtered_metrics = {
            "metrics/explained_variance",
            "metrics/explained_variance_std",
            "metrics/l0",
            "metrics/l1",
            "metrics/mse",
            "metrics/total_tokens_evaluated",
        }

        for metric_key in filtered_metrics:
            assert metric_key not in metrics

    def test_llm_sae_evaluator_handles_ignore_tokens_with_exclude_special_tokens(
        self,
        ts_model: HookedTransformer,
        activation_store: ActivationsStore,
        training_sae: TrainingSAE[Any],
    ):
        # Set up activation store with exclude_special_tokens
        activation_store.exclude_special_tokens = torch.tensor([0, 1, 2])

        evaluator = LLMSaeEvaluator(
            model=ts_model,
            activations_store=activation_store,
            eval_batch_size_prompts=2,
            n_eval_batches=1,
            model_kwargs={},
        )

        activation_scaler = ActivationScaler()

        # Should not raise an error and should return metrics
        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        assert isinstance(metrics, dict)
        assert len(metrics) > 0

    def test_llm_sae_evaluator_handles_no_exclude_special_tokens(
        self,
        ts_model: HookedTransformer,
        activation_store: ActivationsStore,
        training_sae: TrainingSAE[Any],
    ):
        # Set up activation store without exclude_special_tokens
        activation_store.exclude_special_tokens = None

        evaluator = LLMSaeEvaluator(
            model=ts_model,
            activations_store=activation_store,
            eval_batch_size_prompts=2,
            n_eval_batches=1,
            model_kwargs={},
        )

        activation_scaler = ActivationScaler()

        # Should not raise an error and should return metrics
        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        assert isinstance(metrics, dict)
        assert len(metrics) > 0

    def test_llm_sae_evaluator_with_different_batch_sizes(
        self,
        ts_model: HookedTransformer,
        activation_store: ActivationsStore,
        training_sae: TrainingSAE[Any],
    ):
        # Test with different batch size configurations
        evaluator = LLMSaeEvaluator(
            model=ts_model,
            activations_store=activation_store,
            eval_batch_size_prompts=None,  # None should work
            n_eval_batches=2,
            model_kwargs={},
        )

        activation_scaler = ActivationScaler()

        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        assert isinstance(metrics, dict)
        assert len(metrics) > 0

    def test_llm_sae_evaluator_with_model_kwargs(
        self,
        ts_model: HookedTransformer,
        activation_store: ActivationsStore,
        training_sae: TrainingSAE[Any],
    ):
        # Test with model_kwargs - use empty dict to test that the parameter is handled
        model_kwargs = {}
        evaluator = LLMSaeEvaluator(
            model=ts_model,
            activations_store=activation_store,
            eval_batch_size_prompts=2,
            n_eval_batches=1,
            model_kwargs=model_kwargs,
        )

        activation_scaler = ActivationScaler()

        metrics = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        assert isinstance(metrics, dict)
        assert len(metrics) > 0

    def test_llm_sae_evaluator_consistent_results(
        self,
        evaluator: LLMSaeEvaluator[Any],
        training_sae: TrainingSAE[Any],
        activation_store: ActivationsStore,
    ):
        # Test that multiple calls return consistent results
        activation_scaler = ActivationScaler()

        metrics1 = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        metrics2 = evaluator(
            sae=training_sae,
            data_provider=activation_store,
            activation_scaler=activation_scaler,
        )

        # Results should be identical for the same inputs
        assert metrics1.keys() == metrics2.keys()
        for key in metrics1:
            if isinstance(metrics1[key], dict):
                assert metrics1[key].keys() == metrics2[key].keys()
            # Note: Due to potential randomness in evaluation, we don't assert exact equality
            # but we do check that the structure is consistent


def test_LanguageModelSAETrainingRunner_saves_final_output_and_checkpoints(
    tmp_path: Path, ts_model: HookedTransformer
):
    """Test that save_final_sae saves the model weights and config and final checkpoint."""
    output_path = tmp_path / "test_output"
    checkpoint_path = tmp_path / "checkpoints"
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="batchtopk",
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        model_batch_size=1,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        n_checkpoints=0,
        save_final_checkpoint=True,
        checkpoint_path=str(checkpoint_path),
        output_path=str(output_path),
        rescale_acts_by_decoder_norm=False,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)

    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())

    runner.run()

    # Check that model files exist
    assert (output_path / "sae_weights.safetensors").exists()
    assert (output_path / "cfg.json").exists()

    # Check that checkpoint files exist
    assert (checkpoint_path / "final_100" / "sae_weights.safetensors").exists()
    assert (checkpoint_path / "final_100" / "cfg.json").exists()

    output_sae = SAE.load_from_disk(output_path)
    checkpoint_sae = TrainingSAE.load_from_disk(checkpoint_path / "final_100")

    # we should save the inference model in the final output, not the training model
    assert sae.cfg.architecture() == "batchtopk"
    assert output_sae.cfg.architecture() == "jumprelu"
    assert checkpoint_sae.cfg.metadata.training_architecture == "batchtopk"
    assert output_sae.cfg.metadata.training_architecture == "batchtopk"
    assert checkpoint_sae.cfg.metadata.training_architecture_details == {
        "decoder_init_norm": 0.1,
        "aux_loss_coefficient": 1.0,
        "use_sparse_activations": False,
        "k": 10,
        "rescale_acts_by_decoder_norm": False,
        "topk_threshold_lr": 0.02,
        "use_per_latent_aux_loss": False,
    }
    assert (
        output_sae.cfg.metadata.training_architecture_details
        == checkpoint_sae.cfg.metadata.training_architecture_details
    )
    # batchtopk with k=10 caps the mean l0 at 10
    assert 0 < checkpoint_sae.cfg.metadata["l0"] <= 10
    assert checkpoint_sae.cfg.metadata["num_dead_features"] == 0
    assert output_sae.cfg.metadata["l0"] == checkpoint_sae.cfg.metadata["l0"]
    assert (
        output_sae.cfg.metadata["num_dead_features"]
        == checkpoint_sae.cfg.metadata["num_dead_features"]
    )

    # Models should have the same architecture and dimensions
    assert output_sae.cfg.d_in == checkpoint_sae.cfg.d_in
    assert output_sae.cfg.d_sae == checkpoint_sae.cfg.d_sae

    # Weight tensors should be identical
    assert torch.allclose(output_sae.W_enc, checkpoint_sae.W_enc)

    assert torch.allclose(output_sae.W_dec, checkpoint_sae.W_dec)
    # Handle b_enc which might not exist in all architectures
    if hasattr(output_sae, "b_enc") and hasattr(checkpoint_sae, "b_enc"):
        assert torch.allclose(output_sae.b_enc, checkpoint_sae.b_enc)  # type: ignore

    assert torch.allclose(output_sae.b_dec, checkpoint_sae.b_dec)


def test_LanguageModelSAETrainingRunner_save_final_sae_saves_sparsity_when_provided(
    tmp_path: Path, ts_model: HookedTransformer
):
    """Test that save_final_sae saves sparsity data when provided."""
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        model_batch_size=1,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        n_checkpoints=0,
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)

    output_path = tmp_path / "test_output"
    sae = TrainingSAE.from_dict(cfg.get_training_sae_cfg_dict())
    sparsity_tensor = torch.randn(128)  # d_sae features

    runner.save_final_sae(
        sae=sae, output_path=str(output_path), log_feature_sparsity=sparsity_tensor
    )

    # Check that sparsity file exists
    assert (output_path / "sparsity.safetensors").exists()


def test_LanguageModelSAETrainingRunner_skips_save_final_sae_when_output_path_none(
    ts_model: HookedTransformer,
):
    """Test that runner skips save_final_sae when output_path is None."""
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        model_batch_size=1,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        n_checkpoints=0,
        output_path=None,  # Explicitly set to None
    )
    runner = LanguageModelSAETrainingRunner(cfg, override_model=ts_model)

    sae = runner.run()

    # Check that the SAE was returned
    assert sae is not None
    assert not Path("output").exists()


class TestResumeFromCheckpoint:
    """Tests for the resume_from_checkpoint functionality."""

    @pytest.fixture
    def small_training_cfg(self, tmp_path: Path):
        """Creates a config for a small training run."""
        return build_runner_cfg_for_arch(
            architecture="standard",
            d_in=64,
            d_sae=128,
            hook_layer=0,
            checkpoint_path=str(tmp_path),
            model_name=TINYSTORIES_MODEL,
            dataset_path=NEEL_NANDA_C4_10K_DATASET,
            training_tokens=128,
            train_batch_size_tokens=4,
            store_batch_size_prompts=4,
            n_checkpoints=1,
            log_to_wandb=False,
            l1_coefficient=0.01,
            lr=0.001,
        )

    @pytest.fixture
    def model(
        self,
        small_training_cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
    ) -> HookedRootModule:
        return load_model_copy(
            small_training_cfg.model_class_name,
            small_training_cfg.model_name,
            small_training_cfg.model_from_pretrained_kwargs,
        )

    def test_save_checkpoint_includes_training_state(
        self,
        small_training_cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
        model: HookedRootModule,
    ):
        """Test that save_checkpoint saves training state."""
        # Run a small training session
        runner = LanguageModelSAETrainingRunner(
            small_training_cfg, override_model=model
        )
        runner.run()

        # Verify training state was saved
        assert small_training_cfg.checkpoint_path is not None
        checkpoint_dirs = list(Path(small_training_cfg.checkpoint_path).glob("*"))
        assert len(checkpoint_dirs) == 1

        training_state_path = checkpoint_dirs[0] / TRAINER_STATE_FILENAME
        assert training_state_path.exists(), "Training state wasn't saved"

        # Load the training state
        training_state = torch.load(training_state_path)

        # Check the contents of the training state
        assert "optimizer" in training_state
        assert "lr_scheduler" in training_state
        assert "coefficient_schedulers" in training_state
        assert "n_training_samples" in training_state
        assert "n_training_steps" in training_state
        assert "act_freq_scores" in training_state
        assert "n_forward_passes_since_fired" in training_state
        assert "n_frac_active_samples" in training_state
        assert "started_fine_tuning" in training_state

        assert len(training_state["coefficient_schedulers"]) == 1

        # Verify activations store state was saved
        activations_store_path = checkpoint_dirs[0] / ACTIVATIONS_STORE_STATE_FILENAME
        assert activations_store_path.exists(), "Activations store state wasn't saved"

    @pytest.mark.parametrize("architecture", ALL_TRAINING_ARCHITECTURES)
    def test_cli_args_parsing_with_resume(self, architecture: str):
        """Test that CLI args parsing works with --resume_from_checkpoint."""
        args = [
            "--architecture",
            architecture,
            "--model_name",
            "test-model",
            "--dataset_path",
            "test-dataset",
            "--resume_from_checkpoint",
            "/path/to/checkpoint",
        ]
        cfg = _parse_cfg_args(args)

        assert cfg.sae.architecture() == architecture
        assert cfg.model_name == "test-model"
        assert cfg.dataset_path == "test-dataset"
        assert cfg.resume_from_checkpoint == "/path/to/checkpoint"

    def test_resume_from_checkpoint(
        self,
        small_training_cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
        model: HookedRootModule,
    ):
        # First part: train to completion and save a final checkpoint
        first_cfg = small_training_cfg
        first_cfg.training_tokens = 64
        first_cfg.n_checkpoints = 0
        first_cfg.save_final_checkpoint = True

        runner1 = LanguageModelSAETrainingRunner(first_cfg, override_model=model)
        runner1.run()

        assert first_cfg.checkpoint_path is not None
        checkpoint_dirs = list(Path(first_cfg.checkpoint_path).glob("*"))
        assert len(checkpoint_dirs) == 1
        checkpoint_path = checkpoint_dirs[0]

        # Second part: resume with the same token target. The restored trainer
        # state already counts 64 training samples, so the run must take zero
        # training steps and return the checkpointed weights unchanged. A run
        # that failed to restore the checkpoint would train from scratch and
        # produce different weights.
        second_cfg = small_training_cfg
        second_cfg.save_final_checkpoint = False
        second_cfg.resume_from_checkpoint = str(checkpoint_path)

        runner2 = LanguageModelSAETrainingRunner(second_cfg, override_model=model)
        resumed_sae = runner2.run()

        checkpoint_weights = load_file(str(checkpoint_path / SAE_WEIGHTS_FILENAME))
        resumed_state = resumed_sae.state_dict()
        for name, checkpoint_value in checkpoint_weights.items():
            assert_close(resumed_state[name], checkpoint_value)

        # The restored trainer state must reflect the first run's progress
        training_state = torch.load(checkpoint_path / TRAINER_STATE_FILENAME)
        assert training_state["n_training_samples"] == 64

    def test_activations_store_state_preserved(
        self,
        tmp_path: Path,
        small_training_cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
        model: HookedRootModule,
    ):
        """Test that activations store state is preserved exactly when saving and loading."""
        # Create a runner and get some activations
        runner = LanguageModelSAETrainingRunner(
            small_training_cfg, override_model=model
        )

        # Get a few batches to ensure the store has some state
        for _ in range(300):
            runner.activations_store.next_batch()
        assert runner.activations_store.n_dataset_processed > 0

        # Save original activations store state
        orig_state = runner.activations_store.state_dict()

        # Save to disk
        store_path = tmp_path / ACTIVATIONS_STORE_STATE_FILENAME
        runner.activations_store.save(str(store_path))

        # Create a new activations store
        new_store = ActivationsStore.from_config(
            runner.model,
            runner.cfg,
        )

        # Load the saved state
        new_store.load(str(store_path))

        # Compare states
        new_state = new_store.state_dict()

        # Check n_dataset_processed
        assert (
            orig_state["n_dataset_processed"].item()
            == new_state["n_dataset_processed"].item()
        )

    def test_activations_store_load_method(
        self,
        small_training_cfg: LanguageModelSAERunnerConfig[StandardTrainingSAEConfig],
        model: HookedRootModule,
    ):
        """Test that the ActivationsStore load method works correctly."""
        # Run a small training session
        runner = LanguageModelSAETrainingRunner(
            small_training_cfg, override_model=model
        )
        runner.run()

        # Get the checkpoint directory
        assert small_training_cfg.checkpoint_path is not None
        checkpoint_dirs = list(Path(small_training_cfg.checkpoint_path).glob("*"))
        assert len(checkpoint_dirs) == 1

        # Get the activations store state
        activations_store_path = checkpoint_dirs[0] / ACTIVATIONS_STORE_STATE_FILENAME
        assert activations_store_path.exists()

        # Create a new runner
        new_runner = LanguageModelSAETrainingRunner(
            small_training_cfg, override_model=model
        )

        # Test that we can load the activations store state
        new_runner.activations_store.load_from_checkpoint(checkpoint_dirs[0])

    def test_resume_from_cli(self, tmp_path: Path):
        """Test resume from checkpoint using the CLI interface."""
        # First run: short training
        run_id = "test-run-id"  # Fixed run ID for reproducibility
        checkpoint_dir = tmp_path / run_id

        # Create a checkpoint directory structure that matches what the real system expects
        first_args = [
            "--model_name",
            TINYSTORIES_MODEL,
            "--dataset_path",
            NEEL_NANDA_C4_10K_DATASET,
            "--checkpoint_path",
            str(checkpoint_dir),  # Use the fixed path
            "--output_path",
            str(tmp_path / "output"),
            "--wandb_id",
            run_id,  # Use fixed run ID
            "--training_tokens",
            "64",  # Short training
            "--train_batch_size_tokens",
            "4",
            "--store_batch_size_prompts",
            "4",
            "--log_to_wandb",
            "False",
            "--d_in",
            "64",
            "--d_sae",
            "128",
            "--n_checkpoints",
            "1",  # Just one checkpoint at the end
            "--save_final_checkpoint",
            "True",
        ]

        _run_cli(first_args)

        # Find the checkpoint files by exploring the directory structure

        # Find the checkpoint subdirectory - based on the output, we have a nested structure
        # The actual checkpoint is in test-run-id/test-run-id/final_64
        nested_run_dir = checkpoint_dir / run_id
        assert (
            nested_run_dir.exists()
        ), f"Expected nested run directory at {nested_run_dir}"

        # Look for the final_* directory that contains the checkpoint files
        checkpoint_subdirs = list(nested_run_dir.glob("final_*"))
        assert (
            len(checkpoint_subdirs) >= 1
        ), f"Expected at least one final_* directory in {nested_run_dir}"

        # Verify the checkpoint files exist
        final_checkpoint_dir = checkpoint_subdirs[0]
        assert (
            final_checkpoint_dir / "cfg.json"
        ).exists(), f"No cfg.json found in {final_checkpoint_dir}"
        assert (
            final_checkpoint_dir / SAE_WEIGHTS_FILENAME
        ).exists(), f"No sae_weights.safetensors found in {final_checkpoint_dir}"

        # Second run: resume with more tokens
        second_args = [
            "--model_name",
            TINYSTORIES_MODEL,
            "--dataset_path",
            NEEL_NANDA_C4_10K_DATASET,
            "--checkpoint_path",
            str(tmp_path / "continued"),  # Different path
            "--output_path",
            str(tmp_path / "output"),
            "--wandb_id",
            run_id,  # Same run ID
            "--training_tokens",
            "128",  # Twice the tokens
            "--train_batch_size_tokens",
            "4",
            "--store_batch_size_prompts",
            "4",
            "--log_to_wandb",
            "False",
            "--d_in",
            "64",
            "--d_sae",
            "128",
            "--save_final_checkpoint",
            "True",
            "--resume_from_checkpoint",
            str(final_checkpoint_dir),
        ]

        _run_cli(second_args)

        # Find all trainer_state.pt files in the continued directory
        training_state_files = list(
            (tmp_path / "continued").glob(f"**/{TRAINER_STATE_FILENAME}")
        )
        assert (
            len(training_state_files) >= 1
        ), f"Expected at least one trainer_state.pt file in {tmp_path / 'continued'}"

        # The parent directory of the trainer_state.pt file is our checkpoint directory
        final_continued_checkpoint = training_state_files[0].parent

        # Load the training state
        training_state = torch.load(final_continued_checkpoint / TRAINER_STATE_FILENAME)

        # Verify it ran the full training
        assert training_state["n_training_samples"] >= 128


def _train_with_seed(tmp_path: Path, seed: int) -> TrainingSAE[Any]:
    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        checkpoint_path=str(tmp_path),
        training_tokens=64,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        context_size=10,
        n_sequences_in_buffer=4,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        model_class_name="TransformerBridge",
        n_checkpoints=0,
        save_final_checkpoint=False,
        n_batches_for_norm_estimate=10,
        seed=seed,
    )
    return LanguageModelSAETrainingRunner(cfg).run()


def test_LanguageModelSAETrainingRunner_same_seed_gives_identical_saes(tmp_path: Path):
    first = _train_with_seed(tmp_path / "a", seed=7)
    torch.manual_seed(1234)  # the runner must not depend on the RNG state it's handed
    second = _train_with_seed(tmp_path / "b", seed=7)
    for name, param in first.state_dict().items():
        assert torch.equal(param, second.state_dict()[name]), name


def test_LanguageModelSAETrainingRunner_different_seeds_give_different_saes(
    tmp_path: Path,
):
    first = _train_with_seed(tmp_path / "a", seed=7)
    second = _train_with_seed(tmp_path / "b", seed=8)
    assert not torch.equal(first.W_enc, second.W_enc)


def test_LanguageModelSAETrainingRunner_saves_sae_checkpoint_on_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _interrupt(_self: SAETrainer[Any, Any]) -> Any:
        raise InterruptedException()

    monkeypatch.setattr(SAETrainer, "fit", _interrupt)

    cfg = build_runner_cfg_for_arch(
        d_in=64,
        d_sae=128,
        architecture="standard",
        training_tokens=100,
        store_batch_size_prompts=2,
        train_batch_size_tokens=4,
        context_size=10,
        n_sequences_in_buffer=2,
        dataset_path=NEEL_NANDA_C4_10K_DATASET,
        hook_name="blocks.0.hook_resid_post",
        model_name=TINYSTORIES_MODEL,
        model_class_name="TransformerBridge",
        n_checkpoints=0,
        checkpoint_path=str(tmp_path / "checkpoints"),
        output_path=None,
    )
    runner = LanguageModelSAETrainingRunner(cfg)
    with pytest.raises(InterruptedException):
        runner.run()

    assert cfg.checkpoint_path is not None
    checkpoints = [p for p in Path(cfg.checkpoint_path).iterdir() if p.is_dir()]
    assert len(checkpoints) == 1
    checkpoint = checkpoints[0]
    # the interrupted run must be resumable: SAE weights and trainer state, not
    # just the activations store state
    assert (checkpoint / SAE_WEIGHTS_FILENAME).exists()
    assert (checkpoint / TRAINER_STATE_FILENAME).exists()
    assert (checkpoint / ACTIVATIONS_STORE_STATE_FILENAME).exists()
