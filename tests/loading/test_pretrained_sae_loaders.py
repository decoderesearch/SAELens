import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests
import torch
import yaml
from dictionary_learning.trainers import (
    BatchTopKTrainer,
    GatedSAETrainer,
    JumpReluTrainer,
    StandardTrainer,
    TopKTrainer,
)
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKTrainer,
)
from huggingface_hub import hf_hub_download as real_hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from safetensors.torch import load_file, save_file
from sparsify import SparseCoder, SparseCoderConfig

from sae_lens import AbsTopKSAE, JumpReLUSAE, StandardSAE, StandardSAEConfig, TopKSAE
from sae_lens.analysis.sae_transformer_bridge import SAETransformerBridge
from sae_lens.loading.pretrained_sae_loaders import (
    _get_with_rate_limit_retry,
    _infer_gemma_3_raw_cfg_dict,
    befond_huggingface_loader,
    dictionary_learning_sae_huggingface_loader_1,
    gemma_2_sae_huggingface_loader,
    gemma_2_transcoder_huggingface_loader,
    gemma_3_sae_huggingface_loader,
    get_deepseek_r1_config_from_hf,
    get_dictionary_learning_config_1_from_hf,
    get_gemma_2_transcoder_config_from_hf,
    get_gemma_3_config_from_hf,
    get_goodfire_config_from_hf,
    get_goodfire_huggingface_loader,
    get_llama_scope_config_from_hf,
    get_llama_scope_r1_distill_config_from_hf,
    get_mntss_clt_layer_config_from_hf,
    get_mwhanna_transcoder_config_from_hf,
    get_qwen_scope_config_from_hf,
    get_sparsify_config_from_disk,
    get_sparsify_config_from_hf,
    handle_config_defaulting,
    handle_pre_6_0_config,
    llama_scope_r1_distill_sae_huggingface_loader,
    llama_scope_sae_huggingface_loader,
    load_sae_config_from_huggingface,
    mntss_clt_layer_huggingface_loader,
    mwhanna_transcoder_huggingface_loader,
    qwen_scope_sae_huggingface_loader,
    read_sae_components_from_disk,
    sparsify_disk_loader,
    sparsify_huggingface_loader,
    temporal_sae_huggingface_loader,
)
from sae_lens.saes.befond_sae import BeFONDSAE
from sae_lens.saes.sae import SAE
from tests.helpers import assert_close, build_jumprelu_sae_cfg, random_params


def test_load_sae_config_from_huggingface():
    cfg_dict = load_sae_config_from_huggingface(
        "gpt2-small-res-jb",
        sae_id="blocks.0.hook_resid_pre",
    )

    expected_cfg_dict = {
        "d_in": 768,
        "device": "cpu",
        "dtype": "torch.float32",
        "d_sae": 24576,
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "model_name": "gpt2-small",
            "hook_name": "blocks.0.hook_resid_pre",
            "hook_head_index": None,
            "context_size": 128,
            "model_from_pretrained_kwargs": {"center_writing_weights": True},
            "neuronpedia_id": "gpt2-small/0-res-jb",
            "prepend_bos": True,
            "dataset_path": "Skylion007/openwebtext",
            "sae_lens_training_version": None,
        },
        "architecture": "standard",
    }

    assert cfg_dict == expected_cfg_dict


def test_load_sae_config_from_huggingface_connor_rob_hook_z():
    cfg_dict = load_sae_config_from_huggingface(
        "gpt2-small-hook-z-kk",
        sae_id="blocks.0.hook_z",
    )

    expected_cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "hook_z",
        "metadata": {
            "model_name": "gpt2-small",
            "hook_name": "blocks.0.attn.hook_z",
            "hook_head_index": None,
            "prepend_bos": True,
            "dataset_path": "Skylion007/openwebtext",
            "context_size": 128,
            "model_from_pretrained_kwargs": {
                "center_unembed": True,
                "center_writing_weights": True,
                "fold_ln": True,
                "fold_value_biases": True,
            },
            "neuronpedia_id": "gpt2-small/0-att-kk",
            "sae_lens_training_version": None,
        },
        "architecture": "standard",
    }

    assert cfg_dict == expected_cfg_dict


def test_load_old_topk_saes_from_huggingface():
    cfg_dict = load_sae_config_from_huggingface(
        "gpt2-small-resid-post-v5-32k",
        sae_id="blocks.11.hook_resid_post",
    )

    expected_cfg_dict = {
        "d_in": 768,
        "d_sae": 32768,
        "dtype": "torch.float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "layer_norm",
        "reshape_activations": "none",
        "metadata": {
            "model_name": "gpt2-small",
            "hook_name": "blocks.11.hook_resid_post",
            "hook_head_index": None,
            "sae_lens_training_version": None,
            "prepend_bos": False,
            "dataset_path": "Skylion007/openwebtext",
            "context_size": 64,
            "neuronpedia_id": "gpt2-small/11-res_post_32k-oai",
        },
        "architecture": "topk",
        "k": 32,
    }

    assert cfg_dict == expected_cfg_dict


def test_load_sae_config_from_huggingface_gemma_2():
    cfg_dict = load_sae_config_from_huggingface(
        "gemma-scope-2b-pt-res",
        sae_id="embedding/width_4k/average_l0_6",
    )

    expected_cfg_dict = {
        "d_in": 2304,
        "d_sae": 4096,
        "dtype": "float32",
        "apply_b_dec_to_input": False,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "device": "cpu",
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "hook_embed",
            "hook_head_index": None,
            "prepend_bos": True,
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 1024,
            "neuronpedia_id": None,
            "sae_lens_training_version": None,
        },
        "architecture": "jumprelu",
    }

    assert cfg_dict == expected_cfg_dict


@pytest.mark.parametrize(
    (
        "folder_name",
        "architecture",
        "hooks",
        "d_sae",
        "d_in",
        "d_out",
    ),
    [
        (
            "resid_post_all/layer_10_width_262k_l0_small",
            "jumprelu",
            {
                "hook_name": "blocks.10.hook_resid_post",
                "hf_hook_name": "model.layers.10.output",
            },
            262144,
            1152,
            None,
        ),
        (
            "transcoder_all/layer_10_width_262k_l0_small_affine",
            "jumprelu_skip_transcoder",
            {
                "hook_name": "blocks.10.mlp.hook_in",
                "hook_name_out": "blocks.10.hook_mlp_out",
                "hf_hook_name": "model.layers.10.pre_feedforward_layernorm.output",
                "hf_hook_name_out": "model.layers.10.post_feedforward_layernorm.output",
            },
            262144,
            1152,
            1152,
        ),
        (
            "attn_out_all/layer_11_width_16k_l0_small",
            "jumprelu",
            {
                "hook_name": "blocks.11.attn.hook_z",
                "hf_hook_name": "model.layers.11.self_attn.o_proj.input",
            },
            16384,
            1024,
            None,
        ),
    ],
)
def test_get_gemma_3_config_from_hf(
    folder_name: str,
    architecture: str,
    hooks: dict[str, str],
    d_sae: int,
    d_in: int,
    d_out: int | None,
):
    cfg_dict = get_gemma_3_config_from_hf(
        "google/gemma-scope-2-1b-pt", folder_name, "cpu"
    )

    expected_cfg_dict = {
        "architecture": architecture,
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "model_name": "google/gemma-3-1b-pt",
        "hook_head_index": None,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "apply_b_dec_to_input": False,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "device": "cpu",
        **hooks,
    }
    if d_out is not None:
        expected_cfg_dict["d_out"] = d_out
    assert cfg_dict == expected_cfg_dict


@pytest.mark.parametrize(
    "folder_name",
    [
        "resid_post_all/layer_1_width_16k_l0_small",
        "attn_out_all/layer_1_width_16k_l0_small",
        "mlp_out_all/layer_1_width_16k_l0_small",
        "transcoder_all/layer_1_width_16k_l0_small",
    ],
)
def test_get_gemma_3_config_from_hf_hook_names_match_hf_hook_names(
    folder_name: str, monkeypatch: pytest.MonkeyPatch
):
    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        raise EntryNotFoundError("config.json not found")

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.get_safetensors_tensor_shapes",
        lambda *_: {"w_enc": [8, 16], "w_dec": [16, 8]},
    )
    cfg_dict = get_gemma_3_config_from_hf(
        "google/gemma-scope-2-1b-pt", folder_name, "cpu"
    )
    hook_names = {cfg_dict["hf_hook_name"]: cfg_dict["hook_name"]}
    if "hook_name_out" in cfg_dict:
        hook_names[cfg_dict["hf_hook_name_out"]] = cfg_dict["hook_name_out"]

    model = SAETransformerBridge.boot_transformers(
        "hf-internal-testing/tiny-random-Gemma3ForCausalLM", device="cpu"
    )
    hf_model = model.original_model
    tokens = torch.randint(0, 1000, (1, 10))
    _, cache = model.run_with_cache(tokens)

    for hf_hook_name, hook_name in hook_names.items():
        module_name, location = hf_hook_name.rsplit(".", 1)
        captured: list[Any] = []
        handle = hf_model.get_submodule(module_name).register_forward_hook(
            lambda _module, args, output, location=location, captured=captured: (
                captured.append(args if location == "input" else output)
            )
        )
        hf_model(tokens)
        handle.remove()
        hf_act = captured[0][0] if isinstance(captured[0], tuple) else captured[0]
        act = cache[model._resolve_hook_name(hook_name)]
        # hook_z may be split into heads
        assert_close(act.reshape_as(hf_act), hf_act)


@pytest.mark.parametrize(
    ("repo_id", "folder_name", "expected_cfg"),
    [
        (
            "google/gemma-scope-2-1b-pt",
            "resid_post_all/layer_10_width_262k_l0_small",
            {
                "architecture": "jump_relu",
                "model_name": "google/gemma-3-1b-pt",
                "hf_hook_point_in": "model.layers.10.output",
            },
        ),
        (
            "google/gemma-scope-2-4b-it",
            "transcoder_all/layer_5_width_16k_l0_big_affine",
            {
                "architecture": "jump_relu",
                "model_name": "google/gemma-3-4b-it",
                "hf_hook_point_in": "model.layers.5.pre_feedforward_layernorm.output",
                "hf_hook_point_out": "model.layers.5.post_feedforward_layernorm.output",
                "affine_connection": True,
            },
        ),
        (
            "google/gemma-scope-2-12b-pt",
            "attn_out_all/layer_11_width_16k_l0_small",
            {
                "architecture": "jump_relu",
                "model_name": "google/gemma-3-12b-pt",
                "hf_hook_point_in": "model.layers.11.self_attn.o_proj.input",
            },
        ),
        (
            "google/gemma-scope-2-27b-it",
            "mlp_out/layer_17_width_16k_l0_big",
            {
                "architecture": "jump_relu",
                "model_name": "google/gemma-3-27b-it",
                "hf_hook_point_in": "model.layers.17.post_feedforward_layernorm.output",
            },
        ),
        (
            "google/gemma-scope-2-270m-pt",
            "clt/layer_3_width_16k_l0_medium",
            {
                "architecture": "jump_relu",
                "model_name": "google/gemma-3-270m-pt",
                "hf_hook_point_in": "model.layers.3.pre_feedforward_layernorm.output",
                "hf_hook_point_out": "model.layers.3.post_feedforward_layernorm.output",
                "affine_connection": False,
            },
        ),
    ],
)
def test_infer_gemma_3_raw_cfg_dict(
    repo_id: str,
    folder_name: str,
    expected_cfg: dict[str, str],
):
    cfg = _infer_gemma_3_raw_cfg_dict(repo_id, folder_name)
    assert cfg == expected_cfg


def test_infer_gemma_3_raw_cfg_dict_invalid_folder_name():
    with pytest.raises(
        ValueError, match="Could not extract layer number from folder_name"
    ):
        _infer_gemma_3_raw_cfg_dict("google/gemma-scope-2-1b-pt", "invalid_folder_name")


def test_infer_gemma_3_raw_cfg_dict_unknown_hook_type():
    with pytest.raises(ValueError, match="Could not infer hook type from folder_name"):
        _infer_gemma_3_raw_cfg_dict(
            "google/gemma-scope-2-1b-pt", "unknown_hook/layer_5_width_16k"
        )


def test_gemma_3_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo_id = "google/gemma-scope-2-1b-pt"
    folder_name = "resid_post_all/layer_10_width_262k_l0_small"
    device = "cpu"

    # The loader infers d_in and d_sae from the tensor shapes rather than the
    # folder name, so small weights work and avoid writing GBs to disk.
    d_in = 1152
    d_sae = 512

    # Create mock weights matching the expected safetensors format
    W_enc = torch.randn(d_in, d_sae, dtype=torch.float32)
    W_dec = torch.randn(d_sae, d_in, dtype=torch.float32)
    b_enc = torch.randn(d_sae, dtype=torch.float32)
    b_dec = torch.randn(d_in, dtype=torch.float32)
    threshold = torch.randn(d_sae, dtype=torch.float32)

    raw_state_dict = {
        "w_enc": W_enc,
        "w_dec": W_dec,
        "b_enc": b_enc,
        "b_dec": b_dec,
        "threshold": threshold,
    }

    # Save mock weights as safetensors file
    safetensors_path = tmp_path / "params.safetensors"
    save_file(raw_state_dict, safetensors_path)

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,
        subfolder: str | None = None,  # noqa: ARG001
        force_download: bool = False,  # noqa: ARG001
        revision: str | None = None,  # noqa: ARG001
    ) -> str:
        # config.json doesn't exist for this SAE, causing fallback to _infer_gemma_3_raw_cfg_dict
        if filename.endswith("config.json"):
            raise EntryNotFoundError("config.json not found")
        return str(safetensors_path)

    def mock_get_safetensors_tensor_shapes(
        repo_id: str,  # noqa: ARG001
        filename: str,  # noqa: ARG001
    ) -> dict[str, list[int]]:
        return {
            "w_enc": [d_in, d_sae],
            "w_dec": [d_sae, d_in],
            "b_enc": [d_sae],
            "b_dec": [d_in],
            "threshold": [d_sae],
        }

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.get_safetensors_tensor_shapes",
        mock_get_safetensors_tensor_shapes,
    )

    cfg_dict, state_dict, log_sparsity = gemma_3_sae_huggingface_loader(
        repo_id=repo_id,
        folder_name=folder_name,
        device=device,
        force_download=False,
        cfg_overrides=None,
    )

    # Verify config matches expected values from real SAE
    expected_cfg = {
        "architecture": "jumprelu",
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "model_name": "google/gemma-3-1b-pt",
        "hook_name": "blocks.10.hook_resid_post",
        "hook_head_index": None,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "apply_b_dec_to_input": False,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "hf_hook_name": "model.layers.10.output",
        "device": "cpu",
    }
    assert cfg_dict == expected_cfg
    assert log_sparsity is None

    # Verify state dict structure and shapes
    assert set(state_dict.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec", "threshold"}
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)
    assert state_dict["b_enc"].shape == (d_sae,)
    assert state_dict["b_dec"].shape == (d_in,)
    assert state_dict["threshold"].shape == (d_sae,)

    # Verify values match input
    torch.testing.assert_close(state_dict["W_enc"], W_enc)
    torch.testing.assert_close(state_dict["W_dec"], W_dec)
    torch.testing.assert_close(state_dict["b_enc"], b_enc)
    torch.testing.assert_close(state_dict["b_dec"], b_dec)
    torch.testing.assert_close(state_dict["threshold"], threshold)


def test_gemma_3_sae_huggingface_loader_affine_transcoder_matches_gemma_scope_2_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    d_in = 16
    d_sae = 32

    # float64 throughout so the final comparison isn't limited by float32 rounding
    dtype = torch.float64

    # Gemma Scope 2 stores every matrix as (inputs, outputs) and right-multiplies by it
    raw_state_dict = {
        "w_enc": torch.randn(d_in, d_sae, dtype=dtype),
        "w_dec": torch.randn(d_sae, d_in, dtype=dtype),
        "b_enc": torch.randn(d_sae, dtype=dtype),
        "b_dec": torch.randn(d_in, dtype=dtype),
        "threshold": torch.rand(d_sae, dtype=dtype),
        "affine_skip_connection": torch.randn(d_in, d_in, dtype=dtype),
    }
    safetensors_path = tmp_path / "params.safetensors"
    save_file(raw_state_dict, safetensors_path)

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,
        subfolder: str | None = None,  # noqa: ARG001
        force_download: bool = False,  # noqa: ARG001
        revision: str | None = None,  # noqa: ARG001
    ) -> str:
        # config.json doesn't exist, so the config is inferred from the folder name
        if filename.endswith("config.json"):
            raise EntryNotFoundError("config.json not found")
        return str(safetensors_path)

    def mock_get_safetensors_tensor_shapes(
        repo_id: str,  # noqa: ARG001
        filename: str,  # noqa: ARG001
    ) -> dict[str, list[int]]:
        return {k: list(v.shape) for k, v in raw_state_dict.items()}

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.get_safetensors_tensor_shapes",
        mock_get_safetensors_tensor_shapes,
    )

    cfg_dict, state_dict, _ = gemma_3_sae_huggingface_loader(
        repo_id="google/gemma-scope-2-270m-pt",
        folder_name="transcoder_all/layer_5_width_16k_l0_small_affine",
        device="cpu",
        cfg_overrides={"dtype": "float64"},
    )
    cfg_dict = handle_pre_6_0_config(cfg_dict)
    sae = SAE.from_dict(cfg_dict)
    sae.load_state_dict(state_dict)

    x = torch.randn(10, d_in, dtype=dtype)
    pre_acts = x @ raw_state_dict["w_enc"] + raw_state_dict["b_enc"]
    feature_acts = pre_acts.relu() * (pre_acts > raw_state_dict["threshold"])
    expected_out = (
        feature_acts @ raw_state_dict["w_dec"]
        + raw_state_dict["b_dec"]
        + x @ raw_state_dict["affine_skip_connection"]
    )

    assert_close(sae(x), expected_out)


def test_load_sae_config_from_huggingface_gemma_2_hook_z_saes():
    cfg_dict = load_sae_config_from_huggingface(
        "gemma-scope-2b-pt-att",
        sae_id="layer_0/width_16k/average_l0_104",
    )

    expected_cfg_dict = {
        "d_in": 2048,
        "d_sae": 16384,
        "dtype": "float32",
        "apply_b_dec_to_input": False,
        "normalize_activations": "none",
        "reshape_activations": "hook_z",
        "device": "cpu",
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "blocks.0.attn.hook_z",
            "hook_head_index": None,
            "prepend_bos": True,
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 1024,
            "neuronpedia_id": None,
            "sae_lens_training_version": None,
        },
        "architecture": "jumprelu",
    }

    assert cfg_dict == expected_cfg_dict


def test_load_sae_config_from_huggingface_dictionary_learning_1():
    cfg_dict = load_sae_config_from_huggingface(
        "sae_bench_gemma-2-2b_topk_width-2pow16_date-1109",
        sae_id="blocks.12.hook_resid_post__trainer_0",
    )

    expected_cfg_dict = {
        "d_in": 2304,
        "d_sae": 65536,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "blocks.12.hook_resid_post",
            "hook_head_index": None,
            "prepend_bos": True,
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 128,
            "neuronpedia_id": "gemma-2-2b/12-sae_bench-topk-res-65k__trainer_0_step_final",
            "sae_lens_training_version": None,
        },
        "architecture": "topk",
        "k": 20,
    }

    assert cfg_dict == expected_cfg_dict


def test_load_sae_config_from_huggingface_matches_from_pretrained():
    from_pretrained_cfg_dict = SAE.from_pretrained_with_cfg_and_sparsity(
        "gpt2-small-res-jb",
        sae_id="blocks.0.hook_resid_pre",
        device="cpu",
    )[1]
    direct_sae_cfg = load_sae_config_from_huggingface(
        "gpt2-small-res-jb",
        sae_id="blocks.0.hook_resid_pre",
        device="cpu",
    )
    # Normalize dtype format - both "float32" and "torch.float32" are equivalent
    if direct_sae_cfg.get("dtype") == "torch.float32":
        direct_sae_cfg["dtype"] = "float32"
    assert direct_sae_cfg == from_pretrained_cfg_dict


def test_get_gemma_2_transcoder_config_from_hf():
    cfg = get_gemma_2_transcoder_config_from_hf(
        repo_id="google/gemma-scope-2b-pt-transcoders",
        folder_name="layer_3/width_16k/average_l0_54",
        device="cpu",
    )

    expected_cfg = {
        "architecture": "jumprelu_transcoder",
        "d_in": 2304,
        "d_out": 2304,
        "d_sae": 16384,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "gemma-2-2b",
        "hook_name": "blocks.3.ln2.hook_normalized",
        "hook_name_out": "blocks.3.hook_mlp_out",
        "hook_head_index": None,
        "hook_head_index_out": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "apply_b_dec_to_input": False,
    }

    assert cfg == expected_cfg


def test_gemma_2_transcoder_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo_id = "google/gemma-scope-2b-pt-transcoders"
    folder_name = "layer_3/width_16k/average_l0_54"
    device = "cpu"

    # These dimensions match the real config from get_gemma_2_transcoder_config_from_hf
    d_in = 2304
    d_sae = 16384

    # Create mock weights matching the expected npz format
    W_enc = np.random.randn(d_in, d_sae).astype(np.float32)
    W_dec = np.random.randn(d_sae, d_in).astype(np.float32)
    b_enc = np.random.randn(d_sae).astype(np.float32)
    b_dec = np.random.randn(d_in).astype(np.float32)
    threshold = np.random.randn(d_sae).astype(np.float32)

    # Save mock weights as npz file
    npz_file_path = tmp_path / "params.npz"
    np.savez(
        npz_file_path,
        w_enc=W_enc,
        w_dec=W_dec,
        b_enc=b_enc,
        b_dec=b_dec,
        threshold=threshold,
    )

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,  # noqa: ARG001
        force_download: bool = False,  # noqa: ARG001
        revision: str | None = None,  # noqa: ARG001
    ) -> str:
        return str(npz_file_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = gemma_2_transcoder_huggingface_loader(
        repo_id=repo_id,
        folder_name=folder_name,
        device=device,
        force_download=False,
        cfg_overrides=None,
    )

    # Verify config matches the real config from get_gemma_2_transcoder_config_from_hf
    expected_cfg = {
        "architecture": "jumprelu_transcoder",
        "d_in": 2304,
        "d_out": 2304,
        "d_sae": 16384,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "gemma-2-2b",
        "hook_name": "blocks.3.ln2.hook_normalized",
        "hook_name_out": "blocks.3.hook_mlp_out",
        "hook_head_index": None,
        "hook_head_index_out": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "apply_b_dec_to_input": False,
    }
    assert cfg_dict == expected_cfg
    assert log_sparsity is None

    # Verify state dict structure and shapes
    assert set(state_dict.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec", "threshold"}
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)
    assert state_dict["b_enc"].shape == (d_sae,)
    assert state_dict["b_dec"].shape == (d_in,)
    assert state_dict["threshold"].shape == (d_sae,)

    # Verify values match input (converted to torch tensors)
    torch.testing.assert_close(
        state_dict["W_enc"], torch.tensor(W_enc, dtype=torch.float32)
    )
    torch.testing.assert_close(
        state_dict["W_dec"], torch.tensor(W_dec, dtype=torch.float32)
    )
    torch.testing.assert_close(
        state_dict["b_enc"], torch.tensor(b_enc, dtype=torch.float32)
    )
    torch.testing.assert_close(
        state_dict["b_dec"], torch.tensor(b_dec, dtype=torch.float32)
    )
    torch.testing.assert_close(
        state_dict["threshold"], torch.tensor(threshold, dtype=torch.float32)
    )


def test_get_mntss_clt_layer_config_from_hf():
    cfg = get_mntss_clt_layer_config_from_hf(
        repo_id="mntss/clt-gemma-2-2b-426k",
        folder_name="0",
        device="cpu",
    )
    expected_cfg = {
        "architecture": "transcoder",
        "d_in": 2304,
        "d_out": 2304,
        "d_sae": 16384,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "google/gemma-2-2b",
        "hook_name": "blocks.0.hook_resid_mid",
        "hook_name_out": "blocks.0.hook_mlp_out",
        "apply_b_dec_to_input": False,
        "model_from_pretrained_kwargs": {"fold_ln": False},
    }

    assert cfg == expected_cfg


def test_get_mwhanna_transcoder_config_from_hf():
    cfg = get_mwhanna_transcoder_config_from_hf(
        repo_id="mwhanna/qwen3-4b-transcoders",
        folder_name="layer_10.safetensors",
        device="cpu",
    )

    expected_cfg = {
        "architecture": "transcoder",
        "d_in": 2560,
        "d_out": 2560,
        "d_sae": 163840,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "Qwen/Qwen3-4B",
        "hook_name": "blocks.10.mlp.hook_in",
        "hook_name_out": "blocks.10.hook_mlp_out",
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 8192,
        "model_from_pretrained_kwargs": {"fold_ln": False},
        "apply_b_dec_to_input": False,
    }

    assert cfg == expected_cfg


def test_get_mwhanna_transcoder_config_8b_from_hf():
    cfg = get_mwhanna_transcoder_config_from_hf(
        repo_id="mwhanna/qwen3-8b-transcoders",
        folder_name="layer_10.safetensors",
        device="cpu",
    )

    expected_cfg = {
        "architecture": "transcoder",
        "d_in": 4096,
        "d_out": 4096,
        "d_sae": 163840,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "Qwen/Qwen3-8B",
        "hook_name": "blocks.10.mlp.hook_in",
        "hook_name_out": "blocks.10.hook_mlp_out",
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 8192,
        "model_from_pretrained_kwargs": {"fold_ln": False},
        "apply_b_dec_to_input": False,
    }

    assert cfg == expected_cfg


def test_get_mwhanna_transcoder_config_14b_from_hf():
    cfg = get_mwhanna_transcoder_config_from_hf(
        repo_id="mwhanna/qwen3-14b-transcoders",
        folder_name="layer_10.safetensors",
        device="cpu",
    )

    expected_cfg = {
        "architecture": "transcoder",
        "d_in": 5120,
        "d_out": 5120,
        "d_sae": 163840,
        "dtype": "float32",
        "device": "cpu",
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "Qwen/Qwen3-14B",
        "hook_name": "blocks.10.mlp.hook_in",
        "hook_name_out": "blocks.10.hook_mlp_out",
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 8192,
        "model_from_pretrained_kwargs": {"fold_ln": False},
        "apply_b_dec_to_input": False,
    }

    assert cfg == expected_cfg


def test_load_sae_config_from_huggingface_gemma_2_transcoder():
    cfg = load_sae_config_from_huggingface(
        release="gemma-scope-2b-pt-transcoders",
        sae_id="layer_3/width_16k/average_l0_54",
        device="cpu",
    )

    expected_cfg = {
        "d_in": 2304,
        "d_out": 2304,
        "d_sae": 16384,
        "dtype": "float32",
        "device": "cpu",
        "normalize_activations": "none",
        "apply_b_dec_to_input": False,
        "reshape_activations": "none",
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "blocks.3.ln2.hook_normalized",
            "hook_name_out": "blocks.3.hook_mlp_out",
            "hook_head_index": None,
            "hook_head_index_out": None,
            "prepend_bos": True,
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 1024,
            "neuronpedia_id": "gemma-2-2b/3-gemmascope-transcoder-16k",
            "sae_lens_training_version": None,
        },
        "architecture": "jumprelu_transcoder",
    }

    assert cfg == expected_cfg


def test_load_sae_config_from_huggingface_mwhanna_transcoder():
    cfg = load_sae_config_from_huggingface(
        release="mwhanna-qwen3-4b-transcoders",
        sae_id="layer_10",
        device="cpu",
    )

    expected_cfg = {
        "d_in": 2560,
        "d_out": 2560,
        "d_sae": 163840,
        "dtype": "float32",
        "device": "cpu",
        "normalize_activations": "none",
        "apply_b_dec_to_input": False,
        "reshape_activations": "none",
        "metadata": {
            "model_name": "Qwen/Qwen3-4B",
            "hook_name": "blocks.10.mlp.hook_in",
            "hook_name_out": "blocks.10.hook_mlp_out",
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 8192,
            "model_from_pretrained_kwargs": {"fold_ln": False},
            "neuronpedia_id": "qwen3-4b/10-transcoder-hp",
            "prepend_bos": True,
            "sae_lens_training_version": None,
        },
        "architecture": "transcoder",
    }

    assert cfg == expected_cfg


def test_get_deepseek_r1_config_from_hf():
    cfg = get_deepseek_r1_config_from_hf(
        repo_id="some/repo",
        folder_name="DeepSeek-R1-Distill-Llama-8B-SAE-l19.pt",
        device="cpu",
    )

    expected_cfg = {
        "architecture": "standard",
        "d_in": 4096,  # LLaMA 8B hidden size
        "d_sae": 4096 * 16,  # Expansion factor 16
        "dtype": "bfloat16",
        "context_size": 1024,
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "tl_base_model_name": "meta-llama/Llama-3.1-8B",
        "hook_name": "blocks.19.hook_resid_post",
        "hook_head_index": None,
        "prepend_bos": True,
        "dataset_path": "lmsys/lmsys-chat-1m",
        "dataset_trust_remote_code": True,
        "sae_lens_training_version": None,
        "activation_fn": "relu",
        "normalize_activations": "none",
        "device": "cpu",
        "apply_b_dec_to_input": False,
        "finetuning_scaling_factor": False,
    }

    assert cfg == expected_cfg


def test_get_deepseek_r1_config_with_invalid_layer():
    """Test that get_deepseek_r1_config raises ValueError with invalid layer in filename."""
    with pytest.raises(
        ValueError, match="Could not find layer number in filename: invalid_filename.pt"
    ):
        get_deepseek_r1_config_from_hf(
            repo_id="some/repo", folder_name="invalid_filename.pt", device="cpu"
        )


def test_get_llama_scope_config_from_hf():
    cfg = get_llama_scope_config_from_hf(
        repo_id="fnlp/Llama3_1-8B-Base-LXA-32x",
        folder_name="Llama3_1-8B-Base-L0A-32x",
        device="cpu",
        force_download=False,
        cfg_overrides=None,
    )

    expected_cfg = {
        "architecture": "jumprelu",
        "d_in": 4096,
        "d_sae": 4096 * 32,
        "dtype": "bfloat16",
        "device": "cpu",
        "model_name": "meta-llama/Llama-3.1-8B",
        "hook_name": "blocks.0.hook_attn_out",
        "jump_relu_threshold": 1.0616438356164384,
        "hook_head_index": None,
        "activation_fn": "relu",
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "cerebras/SlimPajama-627B",
        "context_size": 1024,
        "dataset_trust_remote_code": True,
        "apply_b_dec_to_input": False,
        "normalize_activations": "expected_average_only_in",
    }

    assert cfg == expected_cfg


def test_get_goodfire_config_from_hf():
    cfg = get_goodfire_config_from_hf(
        repo_id="Goodfire/Llama-3.3-70B-Instruct-SAE-l50",
        folder_name="Llama-3.3-70B-Instruct-SAE-l50.pt",
        device="cpu",
    )
    expected_cfg = {
        "architecture": "standard",
        "d_in": 8192,
        "d_sae": 65536,
        "model_name": "meta-llama/Llama-3.3-70B-Instruct",
        "hook_name": "blocks.50.hook_resid_post",
        "hook_head_index": None,
        "dataset_path": "lmsys/lmsys-chat-1m",
        "apply_b_dec_to_input": False,
        "device": "cpu",
    }
    assert cfg == expected_cfg


def test_get_goodfire_llama_8b_config_from_hf():
    cfg = get_goodfire_config_from_hf(
        repo_id="Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
        folder_name="Llama-3.1-8B-Instruct-SAE-l19.pth",
        device="cpu",
    )
    expected_cfg = {
        "architecture": "standard",
        "d_in": 4096,
        "d_sae": 65536,
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "hook_name": "blocks.19.hook_resid_post",
        "hook_head_index": None,
        "dataset_path": "lmsys/lmsys-chat-1m",
        "apply_b_dec_to_input": False,
        "device": "cpu",
    }
    assert cfg == expected_cfg


def test_get_goodfire_config_from_hf_errors_on_unsupported_sae():
    with pytest.raises(
        ValueError,
        match="Unsupported Goodfire SAE: wrong/repo",
    ):
        get_goodfire_config_from_hf(
            repo_id="wrong/repo",
            folder_name="Llama-3.3-70B-Instruct-SAE-l50.pt",
            device="cpu",
        )
    with pytest.raises(
        ValueError,
        match="Unsupported Goodfire SAE: Goodfire/Llama-3.3-70B-Instruct-SAE-l50/wrong_filename.pt",
    ):
        get_goodfire_config_from_hf(
            repo_id="Goodfire/Llama-3.3-70B-Instruct-SAE-l50",
            folder_name="wrong_filename.pt",
            device="cpu",
        )


def test_our_sae_matches_goodfires_implementation():
    # from https://colab.research.google.com/drive/1IBMQtJqy8JiRk1Q48jDEgTISmtxhlCRL
    class GoodfireSAE(torch.nn.Module):
        def __init__(
            self,
            d_in: int,
            d_hidden: int,
            device: torch.device,
            dtype: torch.dtype = torch.float32,
        ):
            super().__init__()
            self.d_in = d_in
            self.d_hidden = d_hidden
            self.device = device
            self.encoder_linear = torch.nn.Linear(d_in, d_hidden)
            self.decoder_linear = torch.nn.Linear(d_hidden, d_in)
            self.dtype = dtype
            self.to(self.device, self.dtype)

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            """Encode a batch of data using a linear, followed by a ReLU."""
            return torch.nn.functional.relu(self.encoder_linear(x))

        def decode(self, x: torch.Tensor) -> torch.Tensor:
            """Decode a batch of data using a linear."""
            return self.decoder_linear(x)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """SAE forward pass. Returns the reconstruction and the encoded features."""
            f = self.encode(x)
            return self.decode(f), f

    cfg_dict = load_sae_config_from_huggingface(
        release="goodfire-llama-3.3-70b-instruct",
        sae_id="layer_50",
        device="cpu",
    )
    cfg_dict["d_in"] = 128
    cfg_dict["d_sae"] = 256
    cfg_dict["dtype"] = "float32"

    assert cfg_dict["architecture"] == "standard"
    cfg = StandardSAEConfig.from_dict(cfg_dict)

    # make a SAE base on the Goodfire config, but smaller since the real SAE class is huge
    sae = StandardSAE(cfg)
    random_params(sae)

    sae_state_dict = sae.state_dict()
    goodfire_state_dict = {
        "encoder_linear.weight": sae_state_dict["W_enc"].T,
        "encoder_linear.bias": sae_state_dict["b_enc"],
        "decoder_linear.weight": sae_state_dict["W_dec"].T,
        "decoder_linear.bias": sae_state_dict["b_dec"],
    }

    goodfire_sae = GoodfireSAE(d_in=128, d_hidden=256, device=torch.device("cpu"))
    goodfire_sae.load_state_dict(goodfire_state_dict)

    test_input = torch.randn(10, 128)

    output = sae(test_input)
    features = sae.encode(test_input)
    goodfire_output, goodfire_features = goodfire_sae(test_input)

    assert_close(output, goodfire_output, rtol=1e-4, atol=1e-4)
    assert_close(features, goodfire_features, rtol=1e-4, atol=1e-4)


def test_get_goodfire_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo_id = "Goodfire/Llama-3.3-70B-Instruct-SAE-l50"
    folder_name = "Llama-3.3-70B-Instruct-SAE-l50.pt"
    device = "cpu"

    d_in = 128
    d_sae = 256

    encoder_weight = torch.randn(d_sae, d_in)
    decoder_weight = torch.randn(d_in, d_sae)
    encoder_bias = torch.randn(d_sae)
    decoder_bias = torch.randn(d_in)

    raw_state_dict = {
        "encoder_linear.weight": encoder_weight,
        "decoder_linear.weight": decoder_weight,
        "encoder_linear.bias": encoder_bias,
        "decoder_linear.bias": decoder_bias,
    }

    sae_file_path = tmp_path / folder_name
    torch.save(raw_state_dict, sae_file_path)

    def mock_get_goodfire_config_from_hf(
        repo_id: str,  # noqa: ARG001
        folder_name: str,  # noqa: ARG001
        device: str,
        force_download: bool = False,  # noqa: ARG001
        cfg_overrides: dict[str, Any] | None = None,  # noqa: ARG001
    ) -> dict[str, Any]:
        return {
            "architecture": "standard",
            "d_in": d_in,
            "d_sae": d_sae,
            "model_name": "meta-llama/Llama-3.3-70B-Instruct",
            "hook_name": "blocks.50.hook_resid_post",
            "hook_head_index": None,
            "dataset_path": "lmsys/lmsys-chat-1m",
            "apply_b_dec_to_input": False,
            "device": device,
        }

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,  # noqa: ARG001
        force_download: bool = False,  # noqa: ARG001
    ) -> str:
        return str(sae_file_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.get_goodfire_config_from_hf",
        mock_get_goodfire_config_from_hf,
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = get_goodfire_huggingface_loader(
        repo_id=repo_id,
        folder_name=folder_name,
        device=device,
        force_download=False,
        cfg_overrides=None,
    )

    expected_cfg = {
        "architecture": "standard",
        "d_in": d_in,
        "d_sae": d_sae,
        "model_name": "meta-llama/Llama-3.3-70B-Instruct",
        "hook_name": "blocks.50.hook_resid_post",
        "hook_head_index": None,
        "dataset_path": "lmsys/lmsys-chat-1m",
        "apply_b_dec_to_input": False,
        "device": device,
    }

    assert cfg_dict == expected_cfg
    assert log_sparsity is None

    assert set(state_dict.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec"}
    torch.testing.assert_close(state_dict["W_enc"], encoder_weight.T)
    torch.testing.assert_close(state_dict["W_dec"], decoder_weight.T)
    torch.testing.assert_close(state_dict["b_enc"], encoder_bias)
    torch.testing.assert_close(state_dict["b_dec"], decoder_bias)

    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)
    assert state_dict["b_enc"].shape == (d_sae,)
    assert state_dict["b_dec"].shape == (d_in,)


def test_get_llama_scope_r1_distill_config_from_hf():
    cfg = get_llama_scope_r1_distill_config_from_hf(
        repo_id="fnlp/Llama-Scope-R1-Distill",
        folder_name="800M-Slimpajama-0-OpenR1-Math-220k/L5R",
        device="cpu",
        force_download=False,
        cfg_overrides=None,
    )

    expected_cfg = {
        "architecture": "jumprelu",
        "d_in": 4096,  # LLaMA 8B hidden size
        "d_sae": 4096 * 8,  # Expansion factor
        "dtype": "float32",
        "device": "cpu",
        "model_name": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "tl_base_model_name": "meta-llama/Llama-3.1-8B",
        "hook_name": "blocks.5.hook_resid_post",
        "hook_head_index": None,
        "activation_fn": "relu",
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "cerebras/SlimPajama-627B",
        "context_size": 1024,
        "dataset_trust_remote_code": True,
        "apply_b_dec_to_input": False,
        "normalize_activations": "expected_average_only_in",
    }

    assert cfg == expected_cfg


def test_llama_scope_r1_distill_preserves_model_and_tl_base_model_name_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    d_in = 16
    expansion_factor = 4
    d_sae = d_in * expansion_factor

    config_dir = tmp_path / "800M-Slimpajama-0-OpenR1-Math-220k" / "L5R"
    config_dir.mkdir(parents=True)
    with open(config_dir / "config.json", "w") as f:
        json.dump(
            {
                "d_model": d_in,
                "expansion_factor": expansion_factor,
                "hook_point_in": "blocks.5.hook_resid_post",
            },
            f,
        )

    state_dict_raw = {
        "encoder.weight": torch.randn(d_sae, d_in),
        "encoder.bias": torch.randn(d_sae),
        "decoder.weight": torch.randn(d_in, d_sae),
        "decoder.bias": torch.randn(d_in),
        "log_jumprelu_threshold": torch.randn(d_sae),
    }
    safetensors_path = config_dir / "sae_weights.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "config.json" in filename:
            return str(config_dir / "config.json")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, _ = llama_scope_r1_distill_sae_huggingface_loader(
        repo_id="fnlp/Llama-Scope-R1-Distill",
        folder_name="800M-Slimpajama-0-OpenR1-Math-220k/L5R",
        device="cpu",
    )
    defaulted_cfg = handle_config_defaulting(cfg_dict)
    sae = SAE.from_dict(defaulted_cfg)
    sae.load_state_dict(state_dict)

    assert sae.cfg.metadata.model_name == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    assert sae.cfg.metadata.tl_base_model_name == "meta-llama/Llama-3.1-8B"

    saved_dir = tmp_path / "saved_sae"
    sae.save_model(saved_dir)
    reloaded = SAE.load_from_disk(saved_dir)

    assert (
        reloaded.cfg.metadata.model_name == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    )
    assert reloaded.cfg.metadata.tl_base_model_name == "meta-llama/Llama-3.1-8B"


def test_get_llama_scope_r1_distill_config_with_overrides():
    """Test that config overrides work correctly for Llama Scope R1 Distill."""
    cfg_overrides = {
        "device": "cuda",
        "dtype": "float16",
        "d_sae": 8192,
    }

    cfg = get_llama_scope_r1_distill_config_from_hf(
        repo_id="fnlp/Llama-Scope-R1-Distill",
        folder_name="400M-Slimpajama-400M-OpenR1-Math-220k/L10R",
        device="cuda",
        cfg_overrides=cfg_overrides,
    )

    assert cfg["device"] == "cuda"
    assert cfg["dtype"] == "float16"
    assert cfg["d_sae"] == 8192


def test_sparsify_huggingface_loader():
    repo = "EleutherAI/sae-pythia-70m-32k"
    hookpoint = "layers.1"
    # Need to hackily load the SAE in float32 since sparsify doesn't handle dtypes correctly
    sparsify_sae = SparseCoder.load_from_hub(repo, device="cpu", hookpoint=hookpoint)

    cfg_dict, state_dict, _ = sparsify_huggingface_loader(
        "EleutherAI/sae-pythia-70m-32k", folder_name="layers.1"
    )

    assert cfg_dict["d_in"] == sparsify_sae.d_in
    assert cfg_dict["d_sae"] == sparsify_sae.num_latents
    assert cfg_dict["activation_fn_str"] == sparsify_sae.cfg.activation
    assert cfg_dict["activation_fn_kwargs"]["k"] == sparsify_sae.cfg.k

    torch.testing.assert_close(
        state_dict["W_enc"], sparsify_sae.encoder.weight.data.T, check_dtype=False
    )
    torch.testing.assert_close(
        state_dict["b_enc"], sparsify_sae.encoder.bias.data, check_dtype=False
    )
    # sparsify_sae.W_dec is Optional in the type stubs, so first assert it's present
    assert sparsify_sae.W_dec is not None
    torch.testing.assert_close(
        state_dict["W_dec"], sparsify_sae.W_dec.detach(), check_dtype=False
    )
    torch.testing.assert_close(
        state_dict["b_dec"], sparsify_sae.b_dec.data, check_dtype=False
    )


def test_sparsify_disk_loader(tmp_path: Path):
    d_in = 5
    cfg = SparseCoderConfig(
        expansion_factor=3,
        num_latents=d_in * 3,
        k=2,
        normalize_decoder=False,
    )
    sparsify_sae = SparseCoder(d_in, cfg=cfg, dtype=torch.bfloat16)
    path = tmp_path / "layers.0"
    sparsify_sae.save_to_disk(path)

    cfg_dict, state_dict = sparsify_disk_loader(path)

    assert cfg_dict["d_in"] == sparsify_sae.d_in
    assert cfg_dict["d_sae"] == sparsify_sae.num_latents
    assert cfg_dict["activation_fn_str"] == sparsify_sae.cfg.activation
    assert cfg_dict["activation_fn_kwargs"]["k"] == sparsify_sae.cfg.k

    torch.testing.assert_close(state_dict["W_enc"], sparsify_sae.encoder.weight.data.T)
    torch.testing.assert_close(state_dict["b_enc"], sparsify_sae.encoder.bias.data)
    # sparsify_sae.W_dec is Optional in the type stubs, so first assert it's present
    assert sparsify_sae.W_dec is not None
    torch.testing.assert_close(state_dict["W_dec"], sparsify_sae.W_dec.detach())
    torch.testing.assert_close(state_dict["b_dec"], sparsify_sae.b_dec.data)


@pytest.mark.parametrize(
    "sparsify_cfg",
    [
        SparseCoderConfig(num_latents=24, k=3),
        # num_latents=0 means sparsify uses d_in * expansion_factor latents
        SparseCoderConfig(expansion_factor=4, num_latents=0, k=3),
        SparseCoderConfig(num_latents=24, k=3, normalize_decoder=False),
    ],
)
def test_sparsify_disk_loader_sae_matches_sparsify_outputs(
    tmp_path: Path, sparsify_cfg: SparseCoderConfig
):
    d_in = 6
    sparsify_sae = SparseCoder(d_in, cfg=sparsify_cfg, dtype=torch.float32)
    # a new SparseCoder has zero biases, which would hide how they're loaded
    random_params(sparsify_sae)
    path = tmp_path / "layers.0"
    sparsify_sae.save_to_disk(path)

    sae = SAE.load_from_disk(path, converter=sparsify_disk_loader, dtype="float32")

    assert sae.cfg.d_sae == sparsify_sae.num_latents == 24
    x = torch.randn(10, d_in)
    sparsify_out = sparsify_sae(x)
    torch.testing.assert_close(sae.decode(sae.encode(x)), sparsify_out.sae_out)


def test_sparsify_disk_loader_sae_can_be_saved_and_reloaded(tmp_path: Path):
    sparsify_sae = SparseCoder(6, cfg=SparseCoderConfig(num_latents=24, k=3))
    random_params(sparsify_sae)
    sparsify_sae.save_to_disk(tmp_path / "layers.0")
    sae = SAE.load_from_disk(
        tmp_path / "layers.0", converter=sparsify_disk_loader, dtype="float32"
    )

    sae.save_model(tmp_path / "saved")
    reloaded = SAE.load_from_disk(tmp_path / "saved")

    x = torch.randn(10, 6)
    torch.testing.assert_close(reloaded(x), sae(x))


@pytest.mark.parametrize("model", ["EleutherAI/pythia-70m", None])
def test_get_sparsify_config_from_hf_reads_model_name_from_training_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str | None
):
    # tmp_path stands in for the downloaded repo, which may have no training config
    SparseCoder(6, cfg=SparseCoderConfig(num_latents=24, k=3)).save_to_disk(
        tmp_path / "layers.3"
    )
    if model is not None:
        (tmp_path / "config.json").write_text(json.dumps({"model": model}))

    def mock_hf_hub_download(repo_id: str, filename: str, **kwargs: Any) -> str:  # noqa: ARG001
        if not (tmp_path / filename).exists():
            raise EntryNotFoundError(f"{filename} not found")
        return str(tmp_path / filename)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    cfg_dict = get_sparsify_config_from_hf("EleutherAI/sae-repo", "layers.3", "cpu")
    assert cfg_dict["model_name"] == model


def test_sparsify_huggingface_loader_matches_sparsify_on_mlp_sae():
    repo = "EleutherAI/Pythia-160m-SAE-k128-768"
    hookpoint = "layers.8.mlp"
    sparsify_sae = SparseCoder.load_from_hub(repo, hookpoint=hookpoint).float()
    sae = SAE.from_pretrained(repo, hookpoint, converter=sparsify_huggingface_loader)

    x = sparsify_sae.b_dec + torch.randn(10, sparsify_sae.d_in)
    torch.testing.assert_close(sae(x), sparsify_sae(x).sae_out)
    assert sae.cfg.metadata.hook_name == "blocks.8.hook_mlp_out"
    assert sae.cfg.metadata.model_name == "EleutherAI/pythia-160m"


@pytest.mark.parametrize(
    ("folder_name", "hook_name"),
    [
        ("embed_tokens", "hook_embed"),
        ("layers.3", "blocks.3.hook_resid_post"),
        ("layers.3.mlp", "blocks.3.hook_mlp_out"),
        ("gpt_neox.layers.3.attention", "blocks.3.hook_attn_out"),
        ("model.layers.3.self_attn", "blocks.3.hook_attn_out"),
    ],
)
def test_get_sparsify_config_from_disk_maps_hookpoints(
    tmp_path: Path, folder_name: str, hook_name: str
):
    path = tmp_path / folder_name
    SparseCoder(6, cfg=SparseCoderConfig(num_latents=24, k=3)).save_to_disk(path)
    assert get_sparsify_config_from_disk(path)["hook_name"] == hook_name


@pytest.mark.parametrize(
    ("folder_name", "sparsify_cfg", "match"),
    [
        ("layers.3.mlp", SparseCoderConfig(transcode=True), "transcoders"),
        ("layers.3.mlp", SparseCoderConfig(skip_connection=True), "transcoders"),
        ("layers.3.mlp", SparseCoderConfig(activation="groupmax"), "groupmax"),
        ("layers.3.input_layernorm", SparseCoderConfig(), "input_layernorm"),
    ],
)
def test_get_sparsify_config_from_disk_rejects_unsupported_saes(
    tmp_path: Path, folder_name: str, sparsify_cfg: SparseCoderConfig, match: str
):
    path = tmp_path / folder_name
    SparseCoder(6, cfg=sparsify_cfg).save_to_disk(path)
    with pytest.raises(ValueError, match=match):
        get_sparsify_config_from_disk(path)


def _save_old_sparsify_sae(
    path: Path, signed: bool | None, d_in: int = 6, d_sae: int = 24, k: int = 3
) -> dict[str, torch.Tensor]:
    """Write a sparsify SAE in the on-disk format of older sparsify (EleutherAI/sae)
    releases, which stored a ``signed`` flag in cfg.json. Current sparsify no longer
    has that option, so the flag is added to the saved config by hand.
    """
    sparsify_sae = SparseCoder(
        d_in, cfg=SparseCoderConfig(num_latents=d_sae, k=k), dtype=torch.float32
    )
    # random_params only draws non-negative values, which would hide sign errors
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in sparsify_sae.parameters():
            param.copy_(torch.randn(param.shape, generator=generator))
    sparsify_sae.save_to_disk(path)
    cfg = json.loads((path / "cfg.json").read_text())
    if signed is not None:
        cfg["signed"] = signed
    (path / "cfg.json").write_text(json.dumps(cfg))
    return load_file(path / "sae.safetensors")


def _old_sparsify_reference(
    weights: dict[str, torch.Tensor], x: torch.Tensor, k: int, signed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode/decode as older sparsify did, returning (dense feature acts, output)."""
    W_enc = weights["encoder.weight"].T
    pre_acts = (x - weights["b_dec"]) @ W_enc + weights["encoder.bias"]
    if signed:
        # signed: skip the ReLU, pick the top-k by magnitude, keep their signs
        indices = pre_acts.abs().topk(k, dim=-1, sorted=False).indices
        values = pre_acts.gather(-1, indices)
    else:
        pre_acts = pre_acts.relu()
        values, indices = pre_acts.topk(k, dim=-1, sorted=False)
    acts = torch.zeros_like(pre_acts).scatter(-1, indices, values)
    return acts, acts @ weights["W_dec"] + weights["b_dec"]


@pytest.mark.parametrize("signed", [True, False, None])
def test_sparsify_disk_loader_loads_old_signed_topk_as_abstopk(
    tmp_path: Path, signed: bool | None
):
    d_in, d_sae, k = 6, 24, 3
    path = tmp_path / "layers.0"
    weights = _save_old_sparsify_sae(path, signed, d_in, d_sae, k)

    sae = SAE.load_from_disk(path, converter=sparsify_disk_loader, dtype="float32")

    if signed:
        assert isinstance(sae, AbsTopKSAE)
        assert sae.cfg.architecture() == "abstopk"
    else:
        assert isinstance(sae, TopKSAE)
        assert not isinstance(sae, AbsTopKSAE)
        assert sae.cfg.architecture() == "topk"
    assert sae.cfg.k == k
    assert not hasattr(sae.cfg, "signed")

    x = torch.randn(64, d_in, generator=torch.Generator().manual_seed(1)) * 3
    ref_acts, ref_out = _old_sparsify_reference(weights, x, k, signed=bool(signed))
    torch.testing.assert_close(sae.encode(x), ref_acts)
    torch.testing.assert_close(sae(x), ref_out)
    if signed:
        # the signed variant really does keep negative activations
        assert (sae.encode(x) < 0).any()

    # saving and reloading in SAELens format keeps the architecture
    sae.save_model(tmp_path / "saved")
    reloaded = SAE.load_from_disk(tmp_path / "saved")
    assert type(reloaded) is type(sae)
    torch.testing.assert_close(reloaded(x), sae(x))


def test_handle_pre_6_0_config_signed_topk_uses_abstopk():
    cfg_dict = {
        "d_in": 6,
        "d_sae": 24,
        "activation_fn_str": "topk",
        "activation_fn_kwargs": {"k": 3, "signed": True},
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["architecture"] == "abstopk"
    assert result["k"] == 3
    assert "signed" not in result


def test_get_dictionary_learning_config_1_from_hf_andy():
    cfg_dict = get_dictionary_learning_config_1_from_hf(
        "andyrdt/saes-llama-3.1-8b-instruct",
        "resid_post_layer_3/trainer_1",
        device="cpu",
        force_download=False,
        cfg_overrides=None,
    )
    assert cfg_dict == {
        "architecture": "jumprelu",  # BatchTopKSAE uses threshold-based activation
        "d_in": 4096,
        "d_sae": 131072,
        "dtype": "float32",
        "device": "cpu",
        "model_name": "Llama-3.1-8B-Instruct",
        "hook_name": "blocks.3.hook_resid_post",
        "hook_head_index": None,
        "activation_fn": "relu",
        "activation_fn_kwargs": {},
        "apply_b_dec_to_input": True,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "normalize_activations": "none",
        "neuronpedia_id": None,
        "dataset_trust_remote_code": True,
    }


@pytest.mark.skip(
    reason="This takes too long since the files are large. Also redundant-ish with the test below."
)
def test_dictionary_learning_sae_huggingface_loader_1_andy():
    cfg_dict, state_dict, _ = dictionary_learning_sae_huggingface_loader_1(
        "andyrdt/saes-llama-3.1-8b-instruct",
        "resid_post_layer_3/trainer_1",
        device="cpu",
        force_download=False,
        cfg_overrides=None,
    )
    # BatchTopKSAE includes a threshold parameter for JumpReLU-style activation
    assert state_dict.keys() == {"W_enc", "W_dec", "b_dec", "b_enc", "threshold"}
    assert cfg_dict == {
        "architecture": "jumprelu",  # BatchTopKSAE uses threshold-based activation
        "d_in": 4096,
        "d_sae": 131072,
        "dtype": "float32",
        "device": "cpu",
        "model_name": "Llama-3.1-8B-Instruct",
        "hook_name": "blocks.3.hook_resid_post",
        "hook_head_index": None,
        "activation_fn": "relu",
        "activation_fn_kwargs": {},
        "apply_b_dec_to_input": True,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "normalize_activations": "none",
        "neuronpedia_id": None,
        "dataset_trust_remote_code": True,
    }
    assert state_dict["W_enc"].shape == (4096, 131072)
    assert state_dict["W_dec"].shape == (131072, 4096)
    assert state_dict["b_dec"].shape == (4096,)
    assert state_dict["b_enc"].shape == (131072,)
    assert state_dict["threshold"].shape == (131072,)


def test_dictionary_learning_sae_huggingface_loader_1():
    cfg_dict, state_dict, sparsity = dictionary_learning_sae_huggingface_loader_1(
        "canrager/lm_sae",
        "pythia70m_sweep_gated_ctx128_0730/resid_post_layer_3/trainer_0",
        device="cpu",
        force_download=False,
        cfg_overrides=None,
    )
    assert sparsity is None
    assert state_dict.keys() == {"W_enc", "W_dec", "b_dec", "b_mag", "b_gate", "r_mag"}
    assert cfg_dict == {
        "architecture": "gated",
        "d_in": 512,
        "d_sae": 4096,
        "dtype": "float32",
        "device": "cpu",
        "model_name": "pythia-70m-deduped",
        "hook_name": "blocks.3.hook_resid_post",
        "hook_head_index": None,
        "activation_fn": "relu",
        "activation_fn_kwargs": {},
        "apply_b_dec_to_input": True,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 128,
        "normalize_activations": "none",
        "neuronpedia_id": None,
        "dataset_trust_remote_code": True,
    }
    assert state_dict["W_enc"].shape == (512, 4096)
    assert state_dict["W_dec"].shape == (4096, 512)
    assert state_dict["b_dec"].shape == (512,)
    assert state_dict["b_mag"].shape == (4096,)
    assert state_dict["b_gate"].shape == (4096,)
    assert state_dict["r_mag"].shape == (4096,)


def test_read_sae_components_from_disk(tmp_path: Path):
    d_in = 256
    d_sae = 512
    device = "cpu"
    dtype = torch.float32

    # Create dummy SAE components
    W_enc = torch.randn(d_in, d_sae, dtype=dtype)
    W_dec = torch.randn(d_sae, d_in, dtype=dtype)
    b_enc = torch.randn(d_sae, dtype=dtype)
    b_dec = torch.randn(d_in, dtype=dtype)

    # Create state dict
    state_dict = {
        "W_enc": W_enc,
        "W_dec": W_dec,
        "b_enc": b_enc,
        "b_dec": b_dec,
    }

    # Save to disk
    weights_path = tmp_path / "sae_weights.safetensors"
    save_file(state_dict, weights_path)

    # Create config dict
    cfg_dict = {
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "device": device,
        "finetuning_scaling_factor": False,
    }

    # Read back from disk
    loaded_cfg_dict, loaded_state_dict = read_sae_components_from_disk(
        cfg_dict=cfg_dict,
        weight_path=weights_path,
        device=device,
    )

    # Check that config dict is returned unchanged (except for finetuning_scaling_factor)
    assert loaded_cfg_dict["d_in"] == d_in
    assert loaded_cfg_dict["d_sae"] == d_sae
    assert loaded_cfg_dict["dtype"] == "float32"
    assert loaded_cfg_dict["device"] == device
    assert loaded_cfg_dict["finetuning_scaling_factor"] is False

    # Check that all tensors are loaded correctly
    assert loaded_state_dict.keys() == {"W_enc", "W_dec", "b_enc", "b_dec"}
    torch.testing.assert_close(loaded_state_dict["W_enc"], W_enc)
    torch.testing.assert_close(loaded_state_dict["W_dec"], W_dec)
    torch.testing.assert_close(loaded_state_dict["b_enc"], b_enc)
    torch.testing.assert_close(loaded_state_dict["b_dec"], b_dec)

    # Check tensor shapes
    assert loaded_state_dict["W_enc"].shape == (d_in, d_sae)
    assert loaded_state_dict["W_dec"].shape == (d_sae, d_in)
    assert loaded_state_dict["b_enc"].shape == (d_sae,)
    assert loaded_state_dict["b_dec"].shape == (d_in,)

    # Check tensor dtypes
    assert loaded_state_dict["W_enc"].dtype == dtype
    assert loaded_state_dict["W_dec"].dtype == dtype
    assert loaded_state_dict["b_enc"].dtype == dtype
    assert loaded_state_dict["b_dec"].dtype == dtype


def test_read_sae_components_from_disk_with_scaling_factor(tmp_path: Path):
    d_in = 128
    d_sae = 256
    device = "cpu"
    dtype = torch.float32

    # Create dummy SAE components with scaling factor
    W_enc = torch.randn(d_in, d_sae, dtype=dtype)
    W_dec = torch.randn(d_sae, d_in, dtype=dtype)
    b_enc = torch.randn(d_sae, dtype=dtype)
    b_dec = torch.randn(d_in, dtype=dtype)
    scaling_factor = torch.tensor([1.5, 2.0, 0.8], dtype=dtype)

    # Create state dict with scaling factor
    state_dict = {
        "W_enc": W_enc,
        "W_dec": W_dec,
        "b_enc": b_enc,
        "b_dec": b_dec,
        "scaling_factor": scaling_factor,
    }

    # Save to disk
    weights_path = tmp_path / "sae_weights.safetensors"
    save_file(state_dict, weights_path)

    # Create config dict with finetuning_scaling_factor enabled
    cfg_dict = {
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "device": device,
        "finetuning_scaling_factor": True,
    }

    # Read back from disk
    loaded_cfg_dict, loaded_state_dict = read_sae_components_from_disk(
        cfg_dict=cfg_dict,
        weight_path=weights_path,
        device=device,
    )

    # Check that scaling factor is renamed to finetuning_scaling_factor
    assert "scaling_factor" not in loaded_state_dict
    assert "finetuning_scaling_factor" in loaded_state_dict
    torch.testing.assert_close(
        loaded_state_dict["finetuning_scaling_factor"], scaling_factor
    )

    # Check that config dict is returned correctly
    assert loaded_cfg_dict["d_in"] == d_in
    assert loaded_cfg_dict["d_sae"] == d_sae
    assert loaded_cfg_dict["dtype"] == "float32"
    assert loaded_cfg_dict["device"] == device
    assert loaded_cfg_dict["finetuning_scaling_factor"] is True

    # Check that other tensors are still there
    assert loaded_state_dict.keys() == {
        "W_enc",
        "W_dec",
        "b_enc",
        "b_dec",
        "finetuning_scaling_factor",
    }
    torch.testing.assert_close(loaded_state_dict["W_enc"], W_enc)
    torch.testing.assert_close(loaded_state_dict["W_dec"], W_dec)
    torch.testing.assert_close(loaded_state_dict["b_enc"], b_enc)
    torch.testing.assert_close(loaded_state_dict["b_dec"], b_dec)


def test_read_sae_components_from_disk_with_ones_scaling_factor(tmp_path: Path):
    d_in = 64
    d_sae = 128
    device = "cpu"
    dtype = torch.float32

    # Create dummy SAE components with scaling factor of all ones
    W_enc = torch.randn(d_in, d_sae, dtype=dtype)
    W_dec = torch.randn(d_sae, d_in, dtype=dtype)
    b_enc = torch.randn(d_sae, dtype=dtype)
    b_dec = torch.randn(d_in, dtype=dtype)
    scaling_factor = torch.ones(3, dtype=dtype)

    # Create state dict with scaling factor
    state_dict = {
        "W_enc": W_enc,
        "W_dec": W_dec,
        "b_enc": b_enc,
        "b_dec": b_dec,
        "scaling_factor": scaling_factor,
    }

    # Save to disk
    weights_path = tmp_path / "sae_weights.safetensors"
    save_file(state_dict, weights_path)

    # Create config dict
    cfg_dict = {
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "device": device,
        "finetuning_scaling_factor": False,
    }

    # Read back from disk
    loaded_cfg_dict, loaded_state_dict = read_sae_components_from_disk(
        cfg_dict=cfg_dict,
        weight_path=weights_path,
        device=device,
    )

    # Check that scaling factor of all ones is removed
    assert "scaling_factor" not in loaded_state_dict
    assert "finetuning_scaling_factor" not in loaded_state_dict
    assert loaded_cfg_dict["finetuning_scaling_factor"] is False

    # Check that config dict is returned correctly
    assert loaded_cfg_dict["d_in"] == d_in
    assert loaded_cfg_dict["d_sae"] == d_sae
    assert loaded_cfg_dict["dtype"] == "float32"
    assert loaded_cfg_dict["device"] == device

    # Check that other tensors are still there
    assert loaded_state_dict.keys() == {"W_enc", "W_dec", "b_enc", "b_dec"}
    torch.testing.assert_close(loaded_state_dict["W_enc"], W_enc)
    torch.testing.assert_close(loaded_state_dict["W_dec"], W_dec)
    torch.testing.assert_close(loaded_state_dict["b_enc"], b_enc)
    torch.testing.assert_close(loaded_state_dict["b_dec"], b_dec)


def test_get_mntss_clt_layer_huggingface_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test the MNTSS CLT layer loader with mocked files."""
    # Test parameters
    repo_id = "test/mntss-clt-repo"
    folder_name = "5"  # layer number
    device = "cpu"

    # Create test dimensions
    d_in = 128
    d_sae = 512

    # Create fake config.yaml
    config_data = {
        "model_name": "test-model",
        "feature_input_hook": "mlp.hook_in",
        "feature_output_hook": "hook_mlp_out",
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)

    # Create the actual tensor data that will be inside the nested structure
    W_enc_tensor = torch.randn(d_sae, d_in)  # This will be transposed
    b_enc_tensor = torch.randn(d_sae)
    b_dec_tensor = torch.randn(d_in)
    W_dec_tensor = torch.randn(d_in, 10)  # Will be summed to (d_in,)

    # Create fake encoder file with placeholder tensors (we'll mock load_file)
    encoder_tensors = {
        "placeholder": torch.tensor(0.0),
    }
    encoder_path = tmp_path / f"W_enc_{folder_name}.safetensors"
    save_file(encoder_tensors, encoder_path)

    # Create fake decoder file with placeholder tensors
    decoder_tensors = {
        "placeholder": torch.tensor(0.0),
    }
    decoder_path = tmp_path / f"W_dec_{folder_name}.safetensors"
    save_file(decoder_tensors, decoder_path)

    # Mock hf_hub_download to return our temporary files
    def mock_hf_hub_download(
        repo_id_arg: str,  # noqa: ARG001
        filename: str,
        force_download: bool = False,  # noqa: ARG001
    ) -> str:
        if filename == "config.yaml":
            return str(config_path)
        if filename == f"W_enc_{folder_name}.safetensors":
            return str(encoder_path)
        if filename == f"W_dec_{folder_name}.safetensors":
            return str(decoder_path)
        raise ValueError(f"Unexpected filename: {filename}")

    # Mock load_safetensors_weights to return the expected nested structure
    def mock_load_safetensors_weights(
        path: str | Path,  # noqa: ARG001
        device: str = "cpu",  # noqa: ARG001
        dtype: torch.dtype | str | None = None,  # noqa: ARG001
    ) -> dict[str, torch.Tensor]:
        path_str = str(path)
        if f"W_enc_{folder_name}.safetensors" in path_str:
            return {
                f"W_enc_{folder_name}": W_enc_tensor,
                f"b_enc_{folder_name}": b_enc_tensor,
                f"b_dec_{folder_name}": b_dec_tensor,
            }
        if f"W_dec_{folder_name}.safetensors" in path_str:
            return {f"W_dec_{folder_name}": W_dec_tensor}
        raise ValueError(f"Unexpected file path: {path_str}")

    # Mock get_safetensors_tensor_shapes to return expected tensor shapes
    def mock_get_safetensors_tensor_shapes(
        repo_id_arg: str,  # noqa: ARG001
        filename: str,  # noqa: ARG001
    ) -> dict[str, list[int]]:
        return {
            f"b_dec_{folder_name}": [d_in],
            f"b_enc_{folder_name}": [d_sae],
            f"W_enc_{folder_name}": [d_sae, d_in],
        }

    # Apply the mocks
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.load_safetensors_weights",
        mock_load_safetensors_weights,
    )
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.get_safetensors_tensor_shapes",
        mock_get_safetensors_tensor_shapes,
    )

    # Call the function
    cfg_dict, state_dict, log_sparsity = mntss_clt_layer_huggingface_loader(
        repo_id=repo_id,
        folder_name=folder_name,
        device=device,
        force_download=False,
        cfg_overrides=None,
    )

    # Verify the config
    expected_cfg = {
        "architecture": "transcoder",
        "d_in": d_in,
        "d_out": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "device": device,
        "activation_fn": "relu",
        "normalize_activations": "none",
        "model_name": "test-model",
        "hook_name": f"blocks.{folder_name}.mlp.hook_in",
        "hook_name_out": f"blocks.{folder_name}.hook_mlp_out",
        "apply_b_dec_to_input": False,
        "model_from_pretrained_kwargs": {"fold_ln": False},
    }

    assert cfg_dict == expected_cfg

    # Verify the state dict structure
    assert set(state_dict.keys()) == {"W_enc", "b_enc", "b_dec", "W_dec"}

    # Verify tensor shapes
    assert state_dict["W_enc"].shape == (d_in, d_sae)  # Transposed from original
    assert state_dict["b_enc"].shape == (d_sae,)
    assert state_dict["b_dec"].shape == (d_in,)
    assert state_dict["W_dec"].shape == (d_in,)  # Summed from (d_in, 10)

    # Verify log_sparsity is None
    assert log_sparsity is None

    # Verify the tensors match expected transformations
    torch.testing.assert_close(state_dict["W_enc"], W_enc_tensor.T)
    torch.testing.assert_close(state_dict["b_enc"], b_enc_tensor)
    torch.testing.assert_close(state_dict["b_dec"], b_dec_tensor)
    torch.testing.assert_close(state_dict["W_dec"], W_dec_tensor.sum(dim=1))


def test_TemporalSAE_config_from_pretrained():
    cfg_dict = load_sae_config_from_huggingface(
        "temporal-sae-gemma-2-2b",
        sae_id="blocks.12.hook_resid_post",
    )

    expected_cfg = {
        "d_in": 2304,
        "d_sae": 9216,
        "n_heads": 4,
        "n_attn_layers": 1,
        "bottleneck_factor": 1,
        "sae_diff_type": "topk",
        "kval_topk": 192,
        "tied_weights": True,
        "dtype": "bfloat16",
        "device": "cpu",
        "normalize_activations": "constant_scalar_rescale",
        "apply_b_dec_to_input": True,
        "reshape_activations": "none",
        "activation_normalization_factor": 0.00666666667,
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "blocks.12.hook_resid_post",
            "dataset_path": "monology/pile-uncopyrighted",
            "neuronpedia_id": "gemma-2-2b/12-temporal-res",
            "prepend_bos": True,
            "sae_lens_training_version": None,
        },
        "architecture": "temporal",
    }

    assert cfg_dict == expected_cfg


def test_load_sae_config_from_huggingface_dictionary_learning_matryoshka():
    cfg_dict = load_sae_config_from_huggingface(
        "saebench_gemma-2-2b_width-2pow12_date-0108",
        sae_id="blocks.12.hook_resid_post__trainer_0",
    )

    expected_cfg_dict = {
        "d_in": 2304,
        "d_sae": 4096,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "model_name": "gemma-2-2b",
            "hook_name": "blocks.12.hook_resid_post",
            "hook_head_index": None,
            "prepend_bos": True,
            "dataset_path": "monology/pile-uncopyrighted",
            "context_size": 1024,
            "neuronpedia_id": "gemma-2-2b/12-sae_bench-matryoshka-res-4k__trainer_0_step_final",
            "sae_lens_training_version": None,
        },
        "architecture": "jumprelu",
    }

    assert cfg_dict == expected_cfg_dict


def test_dictionary_learning_sae_huggingface_loader_1_matryoshka(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo_id = "adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108"
    folder_name = "MatryoshkaBatchTopK_gemma-2-2b__0108/resid_post_layer_12/trainer_0"
    device = "cpu"

    D_IN = 2304
    D_SAE = 4096

    W_enc = torch.randn(D_IN, D_SAE)
    W_dec = torch.randn(D_SAE, D_IN)
    b_enc = torch.randn(D_SAE)
    b_dec = torch.randn(D_IN)
    threshold_scalar = 0.5

    raw_state_dict = {
        "W_enc": W_enc,
        "W_dec": W_dec,
        "b_enc": b_enc,
        "b_dec": b_dec,
        "threshold": torch.tensor(threshold_scalar),
    }

    sae_file_path = tmp_path / "ae.pt"
    torch.save(raw_state_dict, sae_file_path)

    def mock_hf_hub_download(
        repo_id: str,
        filename: str,
        force_download: bool = False,
    ) -> str:
        if filename.endswith("ae.pt"):
            return str(sae_file_path)
        return real_hf_hub_download(
            repo_id=repo_id, filename=filename, force_download=force_download
        )

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, sparsity = dictionary_learning_sae_huggingface_loader_1(
        repo_id,
        folder_name,
        device=device,
        force_download=False,
        cfg_overrides=None,
    )

    assert sparsity is None
    assert state_dict.keys() == {"W_enc", "W_dec", "b_dec", "b_enc", "threshold"}
    assert cfg_dict == {
        "architecture": "jumprelu",
        "d_in": D_IN,
        "d_sae": D_SAE,
        "dtype": "float32",
        "device": device,
        "model_name": "gemma-2-2b",
        "hook_name": "blocks.12.hook_resid_post",
        "hook_head_index": None,
        "activation_fn": "relu",
        "activation_fn_kwargs": {},
        "apply_b_dec_to_input": True,
        "finetuning_scaling_factor": False,
        "sae_lens_training_version": None,
        "prepend_bos": True,
        "dataset_path": "monology/pile-uncopyrighted",
        "context_size": 1024,
        "normalize_activations": "none",
        "neuronpedia_id": None,
        "dataset_trust_remote_code": True,
    }
    torch.testing.assert_close(state_dict["W_enc"], W_enc)
    torch.testing.assert_close(state_dict["W_dec"], W_dec)
    torch.testing.assert_close(state_dict["b_dec"], b_dec)
    torch.testing.assert_close(state_dict["b_enc"], b_enc)
    assert state_dict["threshold"].shape == (D_SAE,)
    assert torch.all(state_dict["threshold"] == threshold_scalar)


def _mock_dictionary_learning_jumprelu_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_state_dict: dict[str, torch.Tensor],
) -> None:
    d_sae, d_in = raw_state_dict["W_dec"].shape
    config = {
        "trainer": {
            "trainer_class": "JumpReluTrainer",
            "dict_class": "JumpReluAutoEncoder",
            "activation_dim": d_in,
            "dict_size": d_sae,
            "layer": 8,
            "lm_name": "EleutherAI/pythia-160m-deduped",
        },
        "buffer": {"ctx_len": 1024},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    sae_path = tmp_path / "ae.pt"
    torch.save(raw_state_dict, sae_path)

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,
        force_download: bool = False,  # noqa: ARG001
    ) -> str:
        return str(sae_path if filename.endswith("ae.pt") else config_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )


def test_dictionary_learning_sae_huggingface_loader_1_jumprelu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    D_IN = 64
    D_SAE = 256
    raw_state_dict = {
        "W_enc": torch.randn(D_IN, D_SAE),
        "b_enc": torch.randn(D_SAE),
        "W_dec": torch.randn(D_SAE, D_IN),
        "b_dec": torch.randn(D_IN),
        "threshold": torch.rand(D_SAE) + 0.1,
    }
    _mock_dictionary_learning_jumprelu_download(tmp_path, monkeypatch, raw_state_dict)

    cfg_dict, state_dict, sparsity = dictionary_learning_sae_huggingface_loader_1(
        "adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108",
        "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_0",
    )

    assert sparsity is None
    assert cfg_dict["architecture"] == "jumprelu"
    assert cfg_dict["apply_b_dec_to_input"] is False
    assert state_dict.keys() == {"W_enc", "W_dec", "b_dec", "b_enc", "threshold"}
    torch.testing.assert_close(state_dict["threshold"], raw_state_dict["threshold"])


def test_from_pretrained_dictionary_learning_jumprelu_matches_reference_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    D_IN = 64
    D_SAE = 256
    W_enc = torch.randn(D_IN, D_SAE) / D_IN**0.5
    b_enc = torch.randn(D_SAE) * 0.3
    W_dec = torch.randn(D_SAE, D_IN)
    b_dec = torch.randn(D_IN)
    threshold = torch.rand(D_SAE) + 0.2
    _mock_dictionary_learning_jumprelu_download(
        tmp_path,
        monkeypatch,
        {
            "W_enc": W_enc,
            "b_enc": b_enc,
            "W_dec": W_dec,
            "b_dec": b_dec,
            "threshold": threshold,
        },
    )

    sae = SAE.from_pretrained(
        "adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108",
        "JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_0",
        converter=dictionary_learning_sae_huggingface_loader_1,
    )

    # Reference: dictionary_learning's JumpReluAutoEncoder.encode / decode
    x = torch.randn(1000, D_IN) * 2
    pre_jump = x @ W_enc + b_enc
    expected_feats = torch.relu(pre_jump * (pre_jump > threshold))
    # the threshold must actually zero out some positive pre-activations
    assert ((pre_jump > 0) & (pre_jump <= threshold)).any()
    assert (expected_feats > 0).any()

    with torch.no_grad():
        feats = sae.encode(x)
        recons = sae.decode(feats)
    torch.testing.assert_close(feats, expected_feats)
    torch.testing.assert_close(recons, expected_feats @ W_dec + b_dec)


# steps must exceed the trainers' default warmup_steps
DL_TRAINER_KWARGS: dict[str, Any] = {
    "steps": 10_000,
    "activation_dim": 32,
    "dict_size": 128,
    "layer": 3,
    "lm_name": "EleutherAI/pythia-70m-deduped",
    "device": "cpu",
}


@pytest.mark.parametrize(
    "make_trainer",
    [
        lambda: StandardTrainer(**DL_TRAINER_KWARGS),
        lambda: GatedSAETrainer(**DL_TRAINER_KWARGS),
        lambda: JumpReluTrainer(**DL_TRAINER_KWARGS),
        lambda: TopKTrainer(k=8, **DL_TRAINER_KWARGS),
        lambda: BatchTopKTrainer(k=8, **DL_TRAINER_KWARGS),
        lambda: MatryoshkaBatchTopKTrainer(
            k=8, group_fractions=[0.25, 0.75], **DL_TRAINER_KWARGS
        ),
    ],
    ids=["standard", "gated", "jumprelu", "topk", "batchtopk", "matryoshka"],
)
def test_from_pretrained_dictionary_learning_sae_matches_dictionary_learning(
    make_trainer: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    trainer = make_trainer()
    ae = trainer.ae
    with torch.no_grad():
        for param in ae.parameters():
            param.copy_(torch.randn_like(param))
        # JumpReLU, BatchTopK and Matryoshka gate on this threshold; TopK ignores it
        if hasattr(ae, "threshold"):
            ae.threshold.copy_(torch.rand_like(ae.threshold) + 0.5)

    # save the same files as dictionary_learning's trainSAE
    (tmp_path / "trainer_0").mkdir()
    config = {"trainer": trainer.config, "buffer": {"ctx_len": 128}}
    (tmp_path / "trainer_0" / "config.json").write_text(json.dumps(config))
    torch.save(ae.state_dict(), tmp_path / "trainer_0" / "ae.pt")

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,
        force_download: bool = False,  # noqa: ARG001
    ) -> str:
        return str(tmp_path / filename)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    # compare in float64 so differing matmul orders don't cause rounding mismatches
    sae = SAE.from_pretrained(
        "fake/dictionary-learning-saes",
        "trainer_0",
        dtype="float64",
        converter=dictionary_learning_sae_huggingface_loader_1,
    )
    ae.double()

    x = torch.randn(500, 32, dtype=torch.float64)
    with torch.no_grad():
        expected_feats = ae.encode(x)
        feats = sae.encode(x)
        assert (expected_feats > 0).any()
        torch.testing.assert_close(feats, expected_feats)
        torch.testing.assert_close(sae.decode(feats), ae.decode(expected_feats))


def test_from_pretrained_warns_when_using_registered_repo_id_directly(
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that a warning is issued when loading using a repo_id that is in the pretrained_saes.yaml."""
    D_IN = 768
    D_SAE = 24576

    # Create mock config and state dict
    mock_cfg_dict = {
        "architecture": "standard",
        "d_in": D_IN,
        "d_sae": D_SAE,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {},
    }
    mock_state_dict = {
        "W_enc": torch.randn(D_IN, D_SAE),
        "W_dec": torch.randn(D_SAE, D_IN),
        "b_enc": torch.zeros(D_SAE),
        "b_dec": torch.zeros(D_IN),
    }

    def mock_sae_lens_loader(
        **_kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor], torch.Tensor | None]:
        return mock_cfg_dict, mock_state_dict, None

    monkeypatch.setattr(
        "sae_lens.saes.sae.NAMED_PRETRAINED_SAE_LOADERS",
        {"sae_lens": mock_sae_lens_loader},
    )
    monkeypatch.setattr(
        "sae_lens.saes.sae.get_conversion_loader_name",
        lambda _release: "sae_lens",
    )

    # Using repo_id "jbloom/GPT2-Small-SAEs-Reformatted" directly should warn
    # because it's registered in pretrained_saes.yaml under "gpt2-small-res-jb"
    with pytest.warns(
        UserWarning,
        match=r"You are loading an SAE using the HuggingFace repo_id.*jbloom/GPT2-Small-SAEs-Reformatted.*directly",
    ):
        SAE.from_pretrained(
            release="jbloom/GPT2-Small-SAEs-Reformatted",
            sae_id="blocks.0.hook_resid_pre",
            device="cpu",
        )


def test_handle_pre_6_0_config_normalize_activations_bool_true():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_name": "blocks.0.hook_resid_pre",
        "normalize_activations": True,
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["normalize_activations"] == "expected_average_only_in"


def test_handle_pre_6_0_config_normalize_activations_bool_false():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_name": "blocks.0.hook_resid_pre",
        "normalize_activations": False,
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["normalize_activations"] == "none"


def test_handle_pre_6_0_config_topk_architecture():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_name": "blocks.0.hook_resid_pre",
        "activation_fn": "topk",
        "activation_fn_kwargs": {"k": 32},
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["architecture"] == "topk"
    assert result["k"] == 32


def test_handle_pre_6_0_config_renames_old_keys():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_point": "blocks.0.hook_resid_pre",
        "hook_point_head_index": 3,
        "activation_fn_str": "relu",
    }
    result = handle_pre_6_0_config(cfg_dict)
    # hook_name goes into metadata
    assert result["metadata"]["hook_name"] == "blocks.0.hook_resid_pre"
    assert result["metadata"]["hook_head_index"] == 3
    # Old keys should not be in result
    assert "hook_point" not in result
    assert "hook_point_head_index" not in result
    assert "activation_fn_str" not in result


def test_handle_pre_6_0_config_hook_z_reshape():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_name": "blocks.0.attn.hook_z",
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["reshape_activations"] == "hook_z"


def test_handle_pre_6_0_config_non_hook_z_no_reshape():
    cfg_dict = {
        "d_in": 768,
        "d_sae": 24576,
        "hook_name": "blocks.0.hook_resid_pre",
    }
    result = handle_pre_6_0_config(cfg_dict)
    assert result["reshape_activations"] == "none"


def test_gemma_2_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Use smaller dimensions to speed up tests
    d_in = 128
    d_sae = 512

    # Create mock weights in npz format
    W_enc = np.random.randn(d_in, d_sae).astype(np.float32)
    W_dec = np.random.randn(d_sae, d_in).astype(np.float32)
    b_enc = np.random.randn(d_sae).astype(np.float32)
    b_dec = np.random.randn(d_in).astype(np.float32)
    threshold = np.random.randn(d_sae).astype(np.float32)

    npz_file_path = tmp_path / "params.npz"
    np.savez(
        npz_file_path,
        w_enc=W_enc,
        w_dec=W_dec,
        b_enc=b_enc,
        b_dec=b_dec,
        threshold=threshold,
    )

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        return str(npz_file_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = gemma_2_sae_huggingface_loader(
        repo_id="google/gemma-scope-2b-pt-res",
        folder_name="layer_20/width_16k/average_l0_71",
        device="cpu",
    )

    # Config uses hardcoded dimensions from get_gemma_2_config_from_hf, not our mock
    assert "d_in" in cfg_dict
    assert "d_sae" in cfg_dict
    assert log_sparsity is None
    assert set(state_dict.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec", "threshold"}
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)


def test_gemma_2_sae_huggingface_loader_embedding_sae_matches_original_on_scaled_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # d_in = 64 makes the rescale factor sqrt(64) = 8, a power of two, so scaling
    # the weights and inputs is exact in float32 and the comparisons can be tight.
    d_in = 64
    d_sae = 32
    W_enc = torch.randn(d_in, d_sae)
    W_dec = torch.randn(d_sae, d_in)
    b_enc = torch.randn(d_sae)
    b_dec = torch.randn(d_in)
    threshold = torch.rand(d_sae)

    npz_file_path = tmp_path / "params.npz"
    np.savez(
        npz_file_path,
        W_enc=W_enc.numpy(),
        W_dec=W_dec.numpy(),
        b_enc=b_enc.numpy(),
        b_dec=b_dec.numpy(),
        threshold=threshold.numpy(),
    )

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        return str(npz_file_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, _ = gemma_2_sae_huggingface_loader(
        repo_id="google/gemma-scope-2b-pt-res",
        folder_name="embedding/width_4k/average_l0_6",
        device="cpu",
        cfg_overrides={"d_in": d_in, "d_sae": d_sae},
    )
    assert cfg_dict["hook_name"] == "hook_embed"
    assert cfg_dict["apply_b_dec_to_input"] is False
    sae = SAE.from_dict(handle_pre_6_0_config(cfg_dict))
    sae.load_state_dict(state_dict)

    # Gemma Scope embedding SAEs were trained on the raw token embeddings, while
    # hook_embed holds the embeddings multiplied by sqrt(d_model).
    raw_embeddings = torch.randn(100, d_in)
    hidden_pre = raw_embeddings @ W_enc + b_enc
    feature_acts = hidden_pre.relu() * (hidden_pre > threshold)
    original_recons = feature_acts @ W_dec + b_dec

    scale = 8.0
    with torch.no_grad():
        sae_feature_acts = sae.encode(raw_embeddings * scale)
        recons = sae(raw_embeddings * scale)

    assert (feature_acts > 0).any()
    assert_close(sae_feature_acts, feature_acts)
    assert_close(recons, original_recons * scale)


def test_llama_scope_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Use smaller dimensions to speed up tests
    d_in = 128
    d_sae = 512

    # Create mock config file
    config_dir = tmp_path / "layer_20" / "k65536"
    config_dir.mkdir(parents=True)
    hyperparams = {
        "d_model": d_in,
        "d_sae": d_sae,
        "hook_point_in": "blocks.20.hook_resid_pre",
        "jump_relu_threshold": 0.001,
        "dataset_average_activation_norm": {"in": 50.0},
    }
    with open(config_dir / "hyperparams.json", "w") as f:
        json.dump(hyperparams, f)

    # Create mock weights in safetensors format
    state_dict_raw = {
        "encoder.weight": torch.randn(d_sae, d_in),
        "encoder.bias": torch.randn(d_sae),
        "decoder.weight": torch.randn(d_in, d_sae),
        "decoder.bias": torch.randn(d_in),
    }
    checkpoint_dir = config_dir / "checkpoints"
    checkpoint_dir.mkdir()
    safetensors_path = checkpoint_dir / "final.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "hyperparams.json" in filename:
            return str(config_dir / "hyperparams.json")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = llama_scope_sae_huggingface_loader(
        repo_id="furonghuang-lab/llama-scope-8b",
        folder_name="layer_20/k65536",
        device="cpu",
    )

    assert cfg_dict["d_in"] == d_in
    assert cfg_dict["d_sae"] == d_sae
    assert log_sparsity is None
    assert "W_enc" in state_dict
    assert "W_dec" in state_dict
    assert "threshold" in state_dict
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)


def test_llama_scope_sae_huggingface_loader_gates_on_decoder_norm_scaled_pre_activations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    d_in = 16
    d_sae = 64
    jump_relu_threshold = 0.3
    average_activation_norm = 2.0
    scaled_threshold = jump_relu_threshold * d_in**0.5 / average_activation_norm

    config_dir = tmp_path / "Llama3_1-8B-Base-L15R-8x"
    config_dir.mkdir()
    hyperparams = {
        "d_model": d_in,
        "d_sae": d_sae,
        "hook_point_in": "blocks.15.hook_resid_post",
        "jump_relu_threshold": jump_relu_threshold,
        "dataset_average_activation_norm": {"in": average_activation_norm},
        "sparsity_include_decoder_norm": True,
    }
    with open(config_dir / "hyperparams.json", "w") as f:
        json.dump(hyperparams, f)

    # Released Llama Scope decoder rows are not unit-norm.
    W_dec_norm = torch.linspace(0.5, 3.0, d_sae)
    W_dec = torch.randn(d_sae, d_in)
    W_dec = W_dec / W_dec.norm(dim=-1, keepdim=True) * W_dec_norm[:, None]
    # With a zero encoder, the pre-activation of latent i is b_enc[i]. Even latents
    # sit 50% above the training gate (hidden_pre * ||W_dec[i]|| > threshold), odd
    # latents 50% below it.
    fires = torch.arange(d_sae) % 2 == 0
    b_enc = torch.where(fires, 1.5, 0.5) * scaled_threshold / W_dec_norm
    state_dict_raw = {
        "encoder.weight": torch.zeros(d_sae, d_in),
        "encoder.bias": b_enc,
        "decoder.weight": W_dec.T.contiguous(),
        "decoder.bias": torch.zeros(d_in),
    }
    checkpoint_dir = config_dir / "checkpoints"
    checkpoint_dir.mkdir()
    safetensors_path = checkpoint_dir / "final.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "hyperparams.json" in filename:
            return str(config_dir / "hyperparams.json")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    _, state_dict, _ = llama_scope_sae_huggingface_loader(
        repo_id="fnlp/Llama3_1-8B-Base-LXR-8x",
        folder_name="Llama3_1-8B-Base-L15R-8x",
        device="cpu",
        cfg_overrides={"dtype": "float32"},
    )

    assert_close(
        state_dict["threshold"] * W_dec_norm,
        torch.full((d_sae,), scaled_threshold),
    )

    sae = JumpReLUSAE(build_jumprelu_sae_cfg(d_in=d_in, d_sae=d_sae))
    sae.load_state_dict(state_dict)
    feature_acts = sae.encode(torch.randn(8, d_in))
    assert torch.equal(feature_acts > 0, fires.expand(8, d_sae))


def test_llama_scope_r1_distill_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Use smaller dimensions to speed up tests
    d_in = 128
    expansion_factor = 4
    d_sae = d_in * expansion_factor

    # Create mock config file
    config_dir = tmp_path / "layer_40" / "k65536"
    config_dir.mkdir(parents=True)
    config = {
        "d_model": d_in,
        "expansion_factor": expansion_factor,
        "hook_point_in": "blocks.40.hook_resid_pre",
    }
    with open(config_dir / "config.json", "w") as f:
        json.dump(config, f)

    # Create mock weights in safetensors format
    state_dict_raw = {
        "encoder.weight": torch.randn(d_sae, d_in),
        "encoder.bias": torch.randn(d_sae),
        "decoder.weight": torch.randn(d_in, d_sae),
        "decoder.bias": torch.randn(d_in),
        "log_jumprelu_threshold": torch.randn(d_sae),
    }
    safetensors_path = config_dir / "sae_weights.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "config.json" in filename:
            return str(config_dir / "config.json")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = llama_scope_r1_distill_sae_huggingface_loader(
        repo_id="fnlp/Llama-Scope-R1-Distill",
        folder_name="layer_40/k65536",
        device="cpu",
    )

    assert cfg_dict["d_in"] == d_in
    assert cfg_dict["d_sae"] == d_sae
    assert log_sparsity is None
    assert "W_enc" in state_dict
    assert "W_dec" in state_dict
    assert "threshold" in state_dict
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)


def test_mwhanna_transcoder_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Use smaller dimensions to avoid memory issues
    d_in = 128
    d_sae = 512

    # Create mock config files
    wandb_config = {
        "d_model": {"value": d_in},
        "d_feature": {"value": d_sae},
        "batch_size": {"value": 1024},
    }
    with open(tmp_path / "wandb-config.yaml", "w") as f:
        yaml.dump(wandb_config, f)

    base_config = {"model_name": "meta-llama/Llama-3.1-8B"}
    with open(tmp_path / "config.yaml", "w") as f:
        yaml.dump(base_config, f)

    # Create mock weights in safetensors format
    state_dict_raw = {
        "W_enc": torch.randn(d_sae, d_in),
        "W_dec": torch.randn(d_sae, d_in),  # d_out same as d_in for transcoder
        "b_enc": torch.randn(d_sae),
        "b_dec": torch.randn(d_in),
        "threshold": torch.randn(d_sae),
    }
    safetensors_path = tmp_path / "layer_0.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "wandb-config.yaml" in filename:
            return str(tmp_path / "wandb-config.yaml")
        if "config.yaml" in filename:
            return str(tmp_path / "config.yaml")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = mwhanna_transcoder_huggingface_loader(
        repo_id="mwhanna/llama3.1_8B_transcoders",
        folder_name="layer_0.safetensors",
        device="cpu",
    )

    assert cfg_dict["d_in"] == d_in
    assert cfg_dict["d_out"] == d_in  # d_out same as d_in
    assert cfg_dict["d_sae"] == d_sae
    assert log_sparsity is None
    assert "W_enc" in state_dict
    assert "W_dec" in state_dict
    # W_enc is transposed in the loader
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)


def test_temporal_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Use smaller dimensions to avoid memory issues
    d_in = 64
    exp_factor = 4
    d_sae = int(d_in * exp_factor)

    # Create mock config file with correct structure for temporal SAE
    config_dir = tmp_path / "layer_0" / "temporal"
    config_dir.mkdir(parents=True)
    conf_yaml = {
        "llm": {"dimin": d_in},
        "sae": {
            "exp_factor": exp_factor,
            "n_heads": 4,
            "n_attn_layers": 2,
            "bottleneck_factor": 4,
            "sae_diff_type": "standard",
            "kval_topk": 32,
            "tied_weights": False,
            "scaling_factor": 1.0,
        },
        "data": {"dtype": "float32"},
    }
    with open(config_dir / "conf.yaml", "w") as f:
        yaml.dump(conf_yaml, f)

    # Create mock weights in safetensors format
    state_dict_raw = {
        "D": torch.randn(d_sae, d_in),  # decoder
        "E": torch.randn(d_sae, d_in),  # encoder
        "b": torch.randn(d_in),  # bias
        "attn_layers.0.weight": torch.randn(d_sae, d_sae),
        "attn_layers.1.weight": torch.randn(d_sae, d_sae),
    }
    safetensors_path = config_dir / "latest_ckpt.safetensors"
    save_file(state_dict_raw, str(safetensors_path))

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        filename = args[1] if len(args) >= 2 else kwargs.get("filename", "")
        if "conf.yaml" in filename:
            return str(config_dir / "conf.yaml")
        return str(safetensors_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = temporal_sae_huggingface_loader(
        repo_id="canrager/temporalSAEs",
        folder_name="layer_0/temporal",
        device="cpu",
    )

    assert cfg_dict["d_in"] == d_in
    assert cfg_dict["d_sae"] == d_sae
    assert log_sparsity is None
    assert "W_enc" in state_dict
    assert "W_dec" in state_dict
    assert "b_dec" in state_dict
    assert state_dict["W_enc"].shape == (d_sae, d_in)
    assert state_dict["W_dec"].shape == (d_sae, d_in)


def test_get_qwen_scope_config_from_hf_qwen3_1_7b():
    cfg = get_qwen_scope_config_from_hf(
        repo_id="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
        folder_name="layer5.sae.pt",
        device="cpu",
    )

    assert cfg["architecture"] == "topk"
    assert cfg["activation_fn"] == "topk"
    assert cfg["activation_fn_kwargs"] == {"k": 50}
    assert cfg["d_in"] == 2048
    assert cfg["d_sae"] == 32768
    assert cfg["model_name"] == "Qwen/Qwen3-1.7B-Base"
    assert cfg["hook_name"] == "blocks.5.hook_resid_post"
    assert cfg["hook_head_index"] is None
    assert cfg["device"] == "cpu"
    assert cfg["normalize_activations"] == "none"
    assert cfg["apply_b_dec_to_input"] is False


def test_get_qwen_scope_config_from_hf_qwen3_5_27b():
    # The 27B repo lacks the "-Base" suffix; ensure parsing handles that.
    cfg = get_qwen_scope_config_from_hf(
        repo_id="Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100",
        folder_name="layer42.sae.pt",
        device="meta",
    )

    assert cfg["activation_fn_kwargs"] == {"k": 100}
    assert cfg["d_in"] == 5120
    assert cfg["d_sae"] == 80 * 1024
    assert cfg["model_name"] == "Qwen/Qwen3.5-27B"
    assert cfg["hook_name"] == "blocks.42.hook_resid_post"
    assert cfg["hf_hook_name"] == "model.layers.42"
    assert cfg["device"] == "meta"


def test_get_qwen_scope_config_from_hf_overrides():
    cfg = get_qwen_scope_config_from_hf(
        repo_id="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
        folder_name="layer0.sae.pt",
        device="cpu",
        cfg_overrides={"dataset_path": "custom/dataset", "context_size": 4096},
    )

    assert cfg["dataset_path"] == "custom/dataset"
    assert cfg["context_size"] == 4096


def test_get_qwen_scope_config_from_hf_invalid_layer():
    with pytest.raises(
        ValueError, match="Could not find layer number in filename: invalid.pt"
    ):
        get_qwen_scope_config_from_hf(
            repo_id="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
            folder_name="invalid.pt",
            device="cpu",
        )


def test_get_qwen_scope_config_from_hf_unknown_model():
    with pytest.raises(ValueError, match="Unknown Qwen Scope base model"):
        get_qwen_scope_config_from_hf(
            repo_id="Qwen/SAE-Res-Qwen99-1B-Base-W32K-L0_50",
            folder_name="layer0.sae.pt",
            device="cpu",
        )


def test_get_qwen_scope_config_from_hf_invalid_repo_id():
    with pytest.raises(ValueError, match="Could not parse Qwen Scope repo_id"):
        get_qwen_scope_config_from_hf(
            repo_id="someone/random-repo",
            folder_name="layer0.sae.pt",
            device="cpu",
        )


def test_qwen_scope_sae_huggingface_loader_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    d_in = 2048
    d_sae = 32 * 1024

    # Qwen Scope stores W_enc as (d_sae, d_in) and W_dec as (d_in, d_sae).
    # The loader transposes both to SAELens convention.
    raw_W_enc = torch.randn(d_sae, d_in)
    raw_W_dec = torch.randn(d_in, d_sae)
    raw_b_enc = torch.randn(d_sae)
    raw_b_dec = torch.randn(d_in)

    sae_path = tmp_path / "layer3.sae.pt"
    torch.save(
        {
            "W_enc": raw_W_enc,
            "W_dec": raw_W_dec,
            "b_enc": raw_b_enc,
            "b_dec": raw_b_dec,
        },
        sae_path,
    )

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        return str(sae_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, log_sparsity = qwen_scope_sae_huggingface_loader(
        repo_id="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
        folder_name="layer3.sae.pt",
        device="cpu",
    )

    assert cfg_dict["d_in"] == d_in
    assert cfg_dict["d_sae"] == d_sae
    assert cfg_dict["activation_fn_kwargs"] == {"k": 50}
    assert cfg_dict["hook_name"] == "blocks.3.hook_resid_post"
    assert log_sparsity is None
    assert set(state_dict.keys()) == {"W_enc", "W_dec", "b_enc", "b_dec"}
    assert state_dict["W_enc"].shape == (d_in, d_sae)
    assert state_dict["W_dec"].shape == (d_sae, d_in)

    # The transpose must preserve the underlying linear operation: in the
    # native Qwen Scope formula, pre_acts = residual @ raw_W_enc.T + b_enc.
    # In SAELens, pre_acts = residual @ W_enc + b_enc. They must agree.
    #
    # The loader stores W_enc/W_dec as `.T.contiguous()`, so each matmul below
    # multiplies a contiguous tensor while the reference multiplies a transposed
    # view. Over these large reduction dims (2048 and 32768) the two layouts can
    # accumulate float32 in a different order on some BLAS backends, so the
    # results agree only up to rounding. Use tolerances that absorb that noise
    # while still catching a real loader regression (which would be orders of
    # magnitude off); the default rtol=1e-5/atol=1e-8 is too tight here and
    # causes intermittent CI failures.
    residual = torch.randn(2, 7, d_in)
    expected_pre_acts = residual @ raw_W_enc.T + raw_b_enc
    actual_pre_acts = residual @ state_dict["W_enc"] + state_dict["b_enc"]
    assert_close(actual_pre_acts, expected_pre_acts, rtol=1e-3, atol=1e-2)

    # Same for the decoder: native is feats @ raw_W_dec.T + b_dec, SAELens is feats @ W_dec + b_dec.
    feats = torch.randn(2, 7, d_sae)
    expected_recon = feats @ raw_W_dec.T + raw_b_dec
    actual_recon = feats @ state_dict["W_dec"] + state_dict["b_dec"]
    assert_close(actual_recon, expected_recon, rtol=1e-3, atol=1e-2)


def test_qwen_scope_sae_loads_via_from_pretrained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    d_in = 64
    d_sae = 256
    k = 8
    layer = 2

    raw_W_enc = torch.randn(d_sae, d_in)
    raw_W_dec = torch.randn(d_in, d_sae)
    raw_b_enc = torch.randn(d_sae)
    raw_b_dec = torch.randn(d_in)

    sae_path = tmp_path / f"layer{layer}.sae.pt"
    torch.save(
        {
            "W_enc": raw_W_enc,
            "W_dec": raw_W_dec,
            "b_enc": raw_b_enc,
            "b_dec": raw_b_dec,
        },
        sae_path,
    )

    def mock_hf_hub_download(*args: Any, **kwargs: Any) -> str:  # noqa: ARG001
        return str(sae_path)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )

    cfg_dict, state_dict, _ = qwen_scope_sae_huggingface_loader(
        repo_id=f"Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_{k}",
        folder_name=f"layer{layer}.sae.pt",
        # Override d_in / d_sae to avoid mismatch with the real Qwen3-1.7B sizes.
        cfg_overrides={"d_in": d_in, "d_sae": d_sae},
        device="cpu",
    )
    cfg_dict = handle_pre_6_0_config(cfg_dict)
    sae = SAE.from_dict(cfg_dict)
    sae.load_state_dict(state_dict)

    residual = torch.randn(3, 5, d_in)
    pre_acts = residual @ raw_W_enc.T + raw_b_enc
    topk_vals, topk_idx = pre_acts.topk(k, dim=-1)
    expected_acts = torch.zeros_like(pre_acts)
    expected_acts.scatter_(-1, topk_idx, topk_vals.relu())

    actual_acts = sae.encode(residual)
    assert_close(actual_acts, expected_acts)


def _fake_response(
    status_code: int, headers: dict[str, str] | None = None
) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    return response


def test_get_with_rate_limit_retry_retries_on_429_and_honors_retry_after(
    monkeypatch: pytest.MonkeyPatch,
):
    responses = iter(
        [
            _fake_response(429, {"Retry-After": "3"}),
            _fake_response(429),
            _fake_response(200),
        ]
    )
    sleeps: list[float] = []

    def fake_get(url: str, **kwargs: Any) -> requests.Response:  # noqa: ARG001
        return next(responses)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(time, "sleep", sleeps.append)

    response = _get_with_rate_limit_retry("http://test/url", {})

    assert response.status_code == 200
    # First delay comes from the Retry-After header, second from exponential backoff
    assert sleeps == [3.0, 2.0]


def test_get_with_rate_limit_retry_raises_after_max_attempts(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> requests.Response:  # noqa: ARG001
        calls.append(url)
        return _fake_response(429)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(time, "sleep", lambda _: None)

    with pytest.raises(requests.HTTPError, match="429"):
        _get_with_rate_limit_retry("http://test/url", {}, max_attempts=3)

    assert len(calls) == 3


def test_get_with_rate_limit_retry_does_not_retry_other_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> requests.Response:  # noqa: ARG001
        calls.append(url)
        return _fake_response(404)

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(requests.HTTPError, match="404"):
        _get_with_rate_limit_retry("http://test/url", {})

    assert len(calls) == 1


def _befond_reference(
    raw: torch.Tensor, fit: dict[str, torch.Tensor], recipe: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    # BeFOND's inference on whitened activations (https://arxiv.org/abs/2610.07389), with
    # the readout of its reference encoder: probabilities times raw-space decoder norms
    decoder, prior = fit["decoder"], fit["prior_logits"]
    bias = fit.get("bias", torch.zeros(decoder.shape[0], dtype=decoder.dtype))
    precision = torch.exp(-fit["log_variance"])
    h = float(recipe["evaluation"]["inference_h"])
    retention = recipe["evaluation"]["inference_prior_retention"]
    beta = recipe["train"].get("kl_beta", 1.0)
    gain = 1 / beta if math.isinf(h) else -math.expm1(-beta * h) / beta

    def backproject(y: torch.Tensor) -> torch.Tensor:
        if precision.numel() == 1:
            return (y @ decoder) * precision
        return (y * precision) @ decoder

    x = (raw - fit["mean"]) @ fit["whitener"]
    drive = backproject(x - bias)
    gram_diagonal = (precision[:, None] * decoder.square()).sum(0)
    if precision.numel() == 1:
        gram_diagonal = precision * decoder.square().sum(0)
    logits = prior.expand(len(x), -1)
    for _ in range(recipe["evaluation"]["steps"]):
        reference = (
            logits if retention == 1 else retention * logits + (1 - retention) * prior
        )
        mean = torch.exp(-torch.nn.functional.softplus(-logits))
        complement = torch.exp(-torch.nn.functional.softplus(logits))
        direction = (
            drive
            - backproject(mean @ decoder.T)
            - beta * (logits - reference)
            - 0.5 * gram_diagonal * (complement - mean)
        )
        logits = logits + gain * direction
    probs = torch.exp(-torch.nn.functional.softplus(-logits))
    active_probs = probs * (probs > 0.5)
    whitened_recons = active_probs @ decoder.T + bias
    decoder_norms = (decoder.T @ fit["dewhitener"]).norm(dim=-1)
    return (
        active_probs * decoder_norms,
        whitened_recons @ fit["dewhitener"] + fit["mean"],
    )


def _write_befond_run(
    run_dir: Path, recipe: dict[str, Any], d_in: int, d_sae: int, shared_variance: bool
) -> dict[str, torch.Tensor]:
    dtype = torch.float64
    fit = {
        "decoder": torch.randn(d_in, d_sae, dtype=dtype) / d_in**0.5,
        "prior_logits": torch.randn(d_sae, dtype=dtype),
        "log_variance": 0.3 * torch.randn(1 if shared_variance else d_in, dtype=dtype),
    }
    if recipe["model"].get("fit_dec_bias", False):
        fit["bias"] = torch.randn(d_in, dtype=dtype)
    (run_dir / "checkpoints").mkdir(parents=True)
    save_file(fit, run_dir / "checkpoints" / "step-00000010.safetensors")
    (run_dir / "config.json").write_text(json.dumps(recipe))

    # ZCA whitening of a random covariance, with exactly inverse whitener and dewhitener
    a = torch.randn(d_in, d_in, dtype=dtype)
    eigenvalues, eigenvectors = torch.linalg.eigh(
        a @ a.T + torch.eye(d_in, dtype=dtype)
    )
    normalization = {
        "mean": torch.randn(d_in, dtype=dtype),
        "whitener": (eigenvectors * eigenvalues.rsqrt()) @ eigenvectors.T,
        "dewhitener": (eigenvectors * eigenvalues.sqrt()) @ eigenvectors.T,
    }
    (run_dir / "normalization").mkdir()
    for name, value in normalization.items():
        np.save(run_dir / "normalization" / f"{name}.npy", value.numpy())
    return fit | normalization


@pytest.mark.parametrize(
    ("recipe", "shared_variance"),
    [
        (
            {
                "model": {
                    "inference_integrator": "etd1",
                    "fit_dec_bias": True,
                    "inference_h": 1.5,
                },
                "evaluation": {
                    "steps": 10,
                    "t_inner": 1,
                    "inference_h": 1.5,
                    "inference_prior_retention": 0.999,
                },
                "train": {},
            },
            False,
        ),
        (
            {
                "model": {"inference_integrator": "etd1", "dec_var_pixelwise": False},
                "evaluation": {
                    "steps": 10,
                    "t_inner": 1,
                    "inference_h": "inf",
                    "inference_prior_retention": 1,
                },
                "train": {"kl_beta": 1.5},
            },
            True,
        ),
    ],
    ids=["per_dim_variance_with_bias", "shared_variance_infinite_step"],
)
def test_befond_huggingface_loader_folds_whitening_without_changing_the_sae(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recipe: dict[str, Any],
    shared_variance: bool,
):
    d_in, d_sae = 6, 12
    recipe["model"] |= {"input_dim": d_in, "num_latents": d_sae}
    fit = _write_befond_run(tmp_path / "run", recipe, d_in, d_sae, shared_variance)

    def mock_hf_hub_download(
        repo_id: str,  # noqa: ARG001
        filename: str,
        repo_type: str | None = None,
        revision: str | None = None,
        force_download: bool = False,  # noqa: ARG001
    ) -> str:
        assert repo_type == "dataset"
        assert revision == "abc123"
        return str(tmp_path / filename)

    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download", mock_hf_hub_download
    )
    cfg_dict, state_dict, _ = befond_huggingface_loader(
        repo_id="principled-adaptation-lab/befond-checkpoints",
        folder_name="run/checkpoints/step-00000010.safetensors",
        cfg_overrides={
            "dtype": "float64",
            "revision": "abc123",
            "hook_name": "blocks.0.hook_resid_post",
        },
    )
    sae = SAE.from_dict(handle_pre_6_0_config(cfg_dict))
    sae.load_state_dict(state_dict)

    raw = torch.randn(64, d_in, dtype=torch.float64) @ fit["dewhitener"] + fit["mean"]
    expected_codes, expected_recons = _befond_reference(raw, fit, recipe)
    codes = sae.encode(raw)

    assert isinstance(sae, BeFONDSAE)
    assert 0 < (expected_codes > 0).float().mean() < 1
    assert torch.equal(codes > 0, expected_codes > 0)
    assert_close(codes, expected_codes)
    assert_close(sae.decode(codes), expected_recons)
    assert_close(sae.W_dec.norm(dim=-1), torch.ones(d_sae, dtype=torch.float64))


def test_get_befond_config_from_hf_rejects_inference_it_cannot_reproduce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # BeFOND's default integrator backtracks with one step size for the whole batch
    recipe = {
        "model": {"input_dim": 4, "num_latents": 8},
        "evaluation": {"steps": 10, "inference_h": 1.5},
    }
    (tmp_path / "config.json").write_text(json.dumps(recipe))
    monkeypatch.setattr(
        "sae_lens.loading.pretrained_sae_loaders.hf_hub_download",
        lambda **_kwargs: str(tmp_path / "config.json"),
    )
    with pytest.raises(ValueError, match="plain ETD1 integrator"):
        befond_huggingface_loader(
            repo_id="principled-adaptation-lab/befond-checkpoints",
            folder_name="run/checkpoints/step-00000010.safetensors",
        )
