"""Where the per-stage fp32 goldens live (copied from h-optimus-0-p150 `goldens.py`, Apache-2.0). The manifest ships with the tests;
the tensors (about 160 MB per sample) do not: `code/scripts/make_goldens.py` writes them to $MIDNIGHT_GOLDENS, else
$MIDNIGHT_DATA/goldens, else <repo>/data/goldens."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "tests" / "goldens" / "manifest.json"
ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_dir() -> Path:
    if os.environ.get("MIDNIGHT_GOLDENS"):
        return Path(os.environ["MIDNIGHT_GOLDENS"]).expanduser()
    return Path(os.environ.get("MIDNIGHT_DATA", ROOT / "data")).expanduser() / "goldens"


def entry(sample: str) -> dict:
    for s in json.loads(MANIFEST.read_text())["samples"]:
        if s["name"] == sample:
            return s
    raise KeyError(f"{sample} not in {MANIFEST.name}")


def load(sample: str) -> dict:
    """The golden tensors of `sample`, after checking the file against the manifest's sha256."""
    from safetensors.torch import load_file

    e = entry(sample)
    path = tensor_dir() / e["file"]
    if sha256(path) != e["file_sha256"]:
        raise ValueError(f"{path}: sha256 differs from {MANIFEST.name}; regenerate with code/scripts/make_goldens.py")
    return load_file(str(path))
