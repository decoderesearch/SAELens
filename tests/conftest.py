import copy
import os
import random
import shutil
import subprocess
from collections.abc import Callable, Iterator
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import wandb
from huggingface_hub import HfApi, file_download
from huggingface_hub.errors import RemoteEntryNotFoundError

from sae_lens.saes.sae import SAE
from sae_lens.saes.standard_sae import StandardSAEConfig
from tests.helpers import TINYSTORIES_MODEL, load_model_cached

torch.set_grad_enabled(True)

# sparsify's triton implementation breaks in CI, so just disable it
os.environ["SPARSIFY_DISABLE_TRITON"] = "1"

# Stop transformers from looking for a safetensors conversion PR every time it loads a
# model without safetensors weights (e.g. tiny-stories-1M). That takes several HF API
# requests per load, and CI hits HF's rate limit.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"


def _memoize(fn: Callable[..., Any], key: Callable[..., str]) -> Callable[..., Any]:
    cache: dict[str, Any] = {}

    @wraps(fn)
    def memoized(*args: Any, **kwargs: Any) -> Any:
        k = key(*args, **kwargs)
        if k not in cache:
            try:
                cache[k] = fn(*args, **kwargs)
            # A missing file stays missing, e.g. a repo with no chat templates folder.
            # Store and raise copies: a raised exception's traceback (and its
            # cause's) keeps every frame it passed through, and the models
            # in their locals, alive.
            except RemoteEntryNotFoundError as e:
                cache[k] = copy.copy(e)
        if isinstance(cache[k], RemoteEntryNotFoundError):
            raise copy.copy(cache[k])
        return cache[k]

    return memoized


def _hf_api_key(self: HfApi, *args: Any, **kwargs: Any) -> str:  # noqa: ARG001
    return repr((args, sorted(kwargs.items())))


def _hf_file_metadata_key(url: str, *args: Any, **kwargs: Any) -> str:  # noqa: ARG001
    return url


@pytest.fixture(autouse=True, scope="session")
def memoize_hf_hub_metadata() -> Iterator[None]:
    # Every model, tokenizer and dataset load asks the HF API about the repo again (its
    # revision, its files, a file's metadata), even when the files are cached. CI
    # jobs share HF's limit of 2500 API requests per 5 minutes (fork PRs, which don't
    # get HF_TOKEN, share a per-IP limit), and hit it. Repos don't change during a test
    # run, so ask each question once per worker.
    list_repo_tree = HfApi.list_repo_tree
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            HfApi, "resolve_revision", _memoize(HfApi.resolve_revision, _hf_api_key)
        )
        monkeypatch.setattr(
            HfApi,
            "list_repo_tree",
            _memoize(lambda *a, **k: tuple(list_repo_tree(*a, **k)), _hf_api_key),
        )
        monkeypatch.setattr(
            file_download,
            "get_hf_file_metadata",
            _memoize(file_download.get_hf_file_metadata, _hf_file_metadata_key),
        )
        yield


@pytest.fixture(autouse=True)
def set_grad_enabled():
    # somehow grad is getting disabled before some tests
    torch.set_grad_enabled(True)


@pytest.fixture(autouse=True)
def reproducibility():
    """Apply various mechanisms to try to prevent nondeterminism in test runs."""
    # I have not in general attempted to verify that the below are necessary
    # for reproducibility, only that they are likely to help and unlikely to
    # hurt.
    # https://pytorch.org/docs/stable/notes/randomness.html#reproducibility
    seed = 0x1234_5678_9ABC_DEF0
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # Python native RNG; docs don't give any limitations on seed range
    random.seed(seed)
    # this is a "legacy" method that operates on a global RandomState
    # sounds like the argument must be in [0, 2**32)
    np.random.seed(seed & 0xFFFF_FFFF)


@pytest.fixture
def ts_model():
    return load_model_cached(TINYSTORIES_MODEL)


# we started running out of space in CI, try cleaing up tmp paths after each test
@pytest.fixture(autouse=True)
def cleanup_tmp_path(tmp_path: Path):
    yield  # This line allows the test to run and use tmp_path
    # After the test is done, clean up the directory
    for item in tmp_path.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def get_disk_usage_mb() -> tuple[float, float]:
    """Get used and available disk space in MB for root filesystem."""
    try:
        result = subprocess.run(
            ["df", "--block-size=1M", "/"], capture_output=True, text=True, timeout=5
        )
        lines = result.stdout.strip().split("\n")
        if len(lines) >= 2:
            parts = lines[1].split()
            if len(parts) >= 4:
                used_mb = float(parts[2].replace("M", ""))
                avail_mb = float(parts[3].replace("M", ""))
                return used_mb, avail_mb
    except Exception:
        pass
    return 0.0, 0.0


@pytest.fixture(autouse=True)
def print_disk_space_after_test_in_CI(
    request: pytest.FixtureRequest, capfd: pytest.CaptureFixture[Any]
) -> Any:
    # Track disk space before test (only in CI)
    is_ci = bool(os.getenv("CI"))
    if is_ci:
        used_before, avail_before = get_disk_usage_mb()
    else:
        used_before, avail_before = 0.0, 0.0

    yield

    # Print disk space change after test (only in CI to avoid spam in local dev)
    if is_ci:
        test_name = request.node.name
        used_after, avail_after = get_disk_usage_mb()

        used_diff = used_after - used_before
        avail_diff = (
            avail_before - avail_after
        )  # Positive means less available (used more)

        # Only print if there's a notable change (>= 5 MB)
        if abs(used_diff) >= 5 or abs(avail_diff) >= 5:
            with capfd.disabled():
                print(f"\n=== Disk change after {test_name} ===", flush=True)  # noqa: T201
                print(  # noqa: T201
                    f"Used: {used_before:.0f}M -> {used_after:.0f}M ({used_diff:+.0f}M)",
                    flush=True,
                )
                print(  # noqa: T201
                    f"Available: {avail_before:.0f}M -> {avail_after:.0f}M ({-avail_diff:+.0f}M)",
                    flush=True,
                )


@pytest.fixture
def gpt2_res_jb_l4_sae() -> SAE[StandardSAEConfig]:
    return SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id="blocks.4.hook_resid_pre",
        device="cpu",
    )


class _FakeWandbArtifact:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def add_file(self, *args: Any, **kwargs: Any) -> None:
        pass


@pytest.fixture
def captured_wandb_logs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(wandb, "init", lambda *_a, **_k: None)
    monkeypatch.setattr(wandb, "finish", lambda *_a, **_k: None)
    monkeypatch.setattr(wandb, "log", lambda d, **_k: logged.append(d))
    monkeypatch.setattr(wandb, "log_artifact", lambda *_a, **_k: None)
    monkeypatch.setattr(wandb, "Histogram", lambda *_a, **_k: None)
    monkeypatch.setattr(wandb, "Artifact", _FakeWandbArtifact)
    return logged
