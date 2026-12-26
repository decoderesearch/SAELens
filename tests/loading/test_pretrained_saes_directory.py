import runpy
from collections import Counter
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest
import yaml
from huggingface_hub import HfApi

from sae_lens.loading.pretrained_saes_directory import (
    PretrainedSAELookup,
    get_config_overrides,
    get_norm_scaling_factor,
    get_pretrained_saes_directory,
    get_releases_for_repo_id,
    get_repo_id_and_folder_name,
)

SYNC_SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "huggingface_sae_sync.py"


def test_get_pretrained_saes_directory():
    sae_directory = get_pretrained_saes_directory()
    assert isinstance(sae_directory, dict)
    expected_result = PretrainedSAELookup(
        release="gpt2-small-res-jb",
        repo_id="jbloom/GPT2-Small-SAEs-Reformatted",
        model="gpt2-small",
        conversion_func=None,
        saes_map={
            "blocks.0.hook_resid_pre": "blocks.0.hook_resid_pre",
            "blocks.1.hook_resid_pre": "blocks.1.hook_resid_pre",
            "blocks.2.hook_resid_pre": "blocks.2.hook_resid_pre",
            "blocks.3.hook_resid_pre": "blocks.3.hook_resid_pre",
            "blocks.4.hook_resid_pre": "blocks.4.hook_resid_pre",
            "blocks.5.hook_resid_pre": "blocks.5.hook_resid_pre",
            "blocks.6.hook_resid_pre": "blocks.6.hook_resid_pre",
            "blocks.7.hook_resid_pre": "blocks.7.hook_resid_pre",
            "blocks.8.hook_resid_pre": "blocks.8.hook_resid_pre",
            "blocks.9.hook_resid_pre": "blocks.9.hook_resid_pre",
            "blocks.10.hook_resid_pre": "blocks.10.hook_resid_pre",
            "blocks.11.hook_resid_pre": "blocks.11.hook_resid_pre",
            "blocks.11.hook_resid_post": "blocks.11.hook_resid_post",
        },
        expected_var_explained={
            "blocks.0.hook_resid_pre": 0.999,
            "blocks.1.hook_resid_pre": 0.999,
            "blocks.2.hook_resid_pre": 0.999,
            "blocks.3.hook_resid_pre": 0.999,
            "blocks.4.hook_resid_pre": 0.9,
            "blocks.5.hook_resid_pre": 0.9,
            "blocks.6.hook_resid_pre": 0.9,
            "blocks.7.hook_resid_pre": 0.9,
            "blocks.8.hook_resid_pre": 0.9,
            "blocks.9.hook_resid_pre": 0.77,
            "blocks.10.hook_resid_pre": 0.77,
            "blocks.11.hook_resid_pre": 0.77,
            "blocks.11.hook_resid_post": 0.77,
        },
        expected_l0={
            "blocks.0.hook_resid_pre": 10.0,
            "blocks.1.hook_resid_pre": 10.0,
            "blocks.2.hook_resid_pre": 18.0,
            "blocks.3.hook_resid_pre": 23.0,
            "blocks.4.hook_resid_pre": 31.0,
            "blocks.5.hook_resid_pre": 41.0,
            "blocks.6.hook_resid_pre": 51.0,
            "blocks.7.hook_resid_pre": 54.0,
            "blocks.8.hook_resid_pre": 60.0,
            "blocks.9.hook_resid_pre": 70.0,
            "blocks.10.hook_resid_pre": 52.0,
            "blocks.11.hook_resid_pre": 56.0,
            "blocks.11.hook_resid_post": 70.0,
        },
        config_overrides={
            "model_from_pretrained_kwargs": {
                "center_writing_weights": True,
            }
        },
        norm_scaling_factor={},
        neuronpedia_id={
            "blocks.0.hook_resid_pre": "gpt2-small/0-res-jb",
            "blocks.1.hook_resid_pre": "gpt2-small/1-res-jb",
            "blocks.2.hook_resid_pre": "gpt2-small/2-res-jb",
            "blocks.3.hook_resid_pre": "gpt2-small/3-res-jb",
            "blocks.4.hook_resid_pre": "gpt2-small/4-res-jb",
            "blocks.5.hook_resid_pre": "gpt2-small/5-res-jb",
            "blocks.6.hook_resid_pre": "gpt2-small/6-res-jb",
            "blocks.7.hook_resid_pre": "gpt2-small/7-res-jb",
            "blocks.8.hook_resid_pre": "gpt2-small/8-res-jb",
            "blocks.9.hook_resid_pre": "gpt2-small/9-res-jb",
            "blocks.10.hook_resid_pre": "gpt2-small/10-res-jb",
            "blocks.11.hook_resid_pre": "gpt2-small/11-res-jb",
            "blocks.11.hook_resid_post": "gpt2-small/12-res-jb",
        },
    )

    assert sae_directory["gpt2-small-res-jb"] == expected_result


def test_get_pretrained_saes_directory_unique_np_ids():
    # ideally this code should be elsewhere but as a stop-gap we'll leave it here.
    df = pd.DataFrame.from_records(
        {k: v.__dict__ for k, v in get_pretrained_saes_directory().items()}
    ).T
    df.drop(
        columns=[
            "repo_id",
            "saes_map",
            "expected_var_explained",
            "expected_l0",
            "config_overrides",
            "conversion_func",
        ],
        inplace=True,
    )
    df["neuronpedia_id_list"] = df["neuronpedia_id"].apply(lambda x: list(x.items()))
    df_exploded = df.explode("neuronpedia_id_list")
    df_exploded[["sae_lens_id", "neuronpedia_id"]] = pd.DataFrame(
        df_exploded["neuronpedia_id_list"].tolist(), index=df_exploded.index
    )
    df_exploded = df_exploded.drop(columns=["neuronpedia_id_list"])
    df_exploded = df_exploded.reset_index(drop=True)
    df_exploded["neuronpedia_set"] = df_exploded["neuronpedia_id"].apply(
        lambda x: "-".join(x.split("/")[-1].split("-")[1:]) if pd.notna(x) else None
    )

    duplicate_ids = df_exploded.groupby("neuronpedia_id").sae_lens_id.apply(
        lambda x: len(x)
    )
    assert (
        duplicate_ids.max() == 1
    ), f"Duplicate IDs found: {duplicate_ids[duplicate_ids > 1]}"


def test_get_repo_id_and_folder_name_release_found():
    repo_id, folder_name = get_repo_id_and_folder_name(
        "gpt2-small-res-jb", sae_id="blocks.0.hook_resid_pre"
    )
    assert repo_id == "jbloom/GPT2-Small-SAEs-Reformatted"
    assert folder_name == "blocks.0.hook_resid_pre"


@pytest.mark.parametrize(
    "release, expected_folder",
    [
        ("gemma-scope-2b-pt-res", "embedding/width_4k/average_l0_111"),
        ("gemma-scope-9b-pt-res", "embedding/width_4k/average_l0_80"),
    ],
)
def test_gemma_scope_canonical_releases_include_embedding_sae(
    release: str, expected_folder: str
):
    repo_id, folder_name = get_repo_id_and_folder_name(
        f"{release}-canonical", sae_id="embedding/width_4k/canonical"
    )
    assert repo_id == f"google/{release}"
    assert folder_name == expected_folder
    assert expected_folder in get_pretrained_saes_directory()[release].saes_map.values()


def test_get_pretrained_saes_directory_saes_map_paths_are_all_str():
    non_str_paths = [
        (release, sae_id, path)
        for release, lookup in get_pretrained_saes_directory().items()
        for sae_id, path in lookup.saes_map.items()
        if not isinstance(path, str)
    ]
    assert non_str_paths == []


def test_huggingface_sae_sync_script_checks_dataset_repos(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    dataset_repo_id = "principled-adaptation-lab/befond-checkpoints"
    release = get_pretrained_saes_directory()["gemma-2-2b-res-befond-50m"]
    missing_path, *present_paths = release.saes_map.values()

    def list_repo_files(
        _self: HfApi,
        repo_id: str,
        *,
        repo_type: str | None = None,
    ) -> list[str]:
        if repo_id != dataset_repo_id:
            return []
        # like the Hub, only find the repo under its own repo type
        if repo_type != "dataset":
            raise ValueError(f"No {repo_type or 'model'} repo named {repo_id}")
        return present_paths

    monkeypatch.setattr(HfApi, "list_repo_files", list_repo_files)
    runpy.run_path(str(SYNC_SCRIPT_PATH))

    reported = capfd.readouterr().out.splitlines()
    assert [line for line in reported if line.startswith(dataset_repo_id)] == [
        f"{dataset_repo_id}  {missing_path}"
    ]


def test_pretrained_saes_yaml_sae_entries_have_known_keys_and_unique_ids():
    known_sae_keys = {
        "id",
        "path",
        "l0",
        "neuronpedia",
        "norm_scaling_factor",
        "variance_explained",
    }
    with files("sae_lens").joinpath("pretrained_saes.yaml").open("r") as file:
        data = yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

    unknown_keys = [
        (release, sae["id"], sorted(set(sae) - known_sae_keys))
        for release, value in data.items()
        for sae in value["saes"]
        if set(sae) - known_sae_keys
    ]
    duplicate_ids = [
        (release, sae_id)
        for release, value in data.items()
        for sae_id, count in Counter(sae["id"] for sae in value["saes"]).items()
        if count > 1
    ]
    assert unknown_keys == []
    assert duplicate_ids == []


def test_get_repo_id_and_folder_name_release_not_found():
    repo_id, folder_name = get_repo_id_and_folder_name("release1", "sae1")
    assert repo_id == "release1"
    assert folder_name == "sae1"


def test_get_repo_id_and_folder_name_raises_error_if_sae_id_not_found():
    with pytest.raises(ValueError):
        get_repo_id_and_folder_name("gpt2-small-res-jb", sae_id="sae1")


def test_get_releases_for_repo_id_found():
    releases = get_releases_for_repo_id("jbloom/GPT2-Small-SAEs-Reformatted")
    assert "gpt2-small-res-jb" in releases


def test_get_releases_for_repo_id_not_found():
    releases = get_releases_for_repo_id("nonexistent/repo")
    assert releases == []


def test_get_config_overrides_with_known_release():
    config_overrides = get_config_overrides(
        "gpt2-small-res-jb", sae_id="blocks.0.hook_resid_pre"
    )
    assert "model_from_pretrained_kwargs" in config_overrides
    assert config_overrides["model_from_pretrained_kwargs"]["center_writing_weights"]
    assert config_overrides["neuronpedia_id"] == "gpt2-small/0-res-jb"


def test_get_config_overrides_with_unknown_release():
    config_overrides = get_config_overrides("nonexistent-release", sae_id="sae1")
    assert config_overrides == {}


def test_get_norm_scaling_factor_llama_scope():
    factor = get_norm_scaling_factor("llama_scope_lxa_32x", "l0a_32x")
    assert factor == pytest.approx(112.21917808219177)


def test_get_norm_scaling_factor_missing_release():
    assert get_norm_scaling_factor("nonexistent-release", "sae1") is None


def test_get_norm_scaling_factor_missing_sae_id():
    assert get_norm_scaling_factor("gpt2-small-res-jb", "nonexistent-sae") is None


def test_get_norm_scaling_factor_release_without_scaling_factors():
    assert (
        get_norm_scaling_factor("gpt2-small-res-jb", "blocks.0.hook_resid_pre") is None
    )
