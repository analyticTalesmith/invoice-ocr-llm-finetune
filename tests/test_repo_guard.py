"""Guard: nothing tracked by git may be a model weight or come from DocILE.

Every adapter in this project descends from run 1, which was trained on DocILE, whose licence forbids
redistribution; DocILE documents, labels and derived files must stay on this machine too. This test
checks what git tracks, so it catches a forced add (`git add -f`) that the .gitignore can't stop.
Skipped outside a git checkout.
"""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOCAL_ONLY_DIRS = ("data/", "runs/", "tools/", "logs/", ".venv/")
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".npz", ".h5")
# Datasets, predictions and archives: DocILE-derived files here are .jsonl, and an archive hides its contents.
DATA_SUFFIXES = (".jsonl", ".parquet", ".arrow", ".csv", ".pkl", ".npy", ".zip", ".tar", ".gz", ".7z")
WEIGHT_PARTS = ("/adapter/", "/checkpoint-", "/runs/")
MAX_BYTES = 10 * 1024 * 1024


def _tracked():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def test_no_local_only_folders_are_tracked():
    assert [p for p in _tracked() if p.startswith(LOCAL_ONLY_DIRS)] == []


def test_no_weights_or_checkpoints_are_tracked():
    bad = [p for p in _tracked() if p.lower().endswith(WEIGHT_SUFFIXES) or any(s in f"/{p}" for s in WEIGHT_PARTS)]
    assert bad == []


def test_no_data_files_or_archives_are_tracked():
    assert [p for p in _tracked() if p.lower().endswith(DATA_SUFFIXES)] == []


def test_no_large_files_are_tracked():
    assert [p for p in _tracked() if (ROOT / p).stat().st_size > MAX_BYTES] == []
