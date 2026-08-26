"""Ensure Unsloth's torch.compile artefacts live under ``model/unsloth_compiled_cache/``."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_unsloth_compile_location() -> Path:
    """Default ``UNSLOTH_COMPILE_LOCATION`` to the repo's model cache unless already set."""
    cache = _REPO_ROOT / "model" / "unsloth_compiled_cache"
    os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(cache.resolve()))
    return cache
