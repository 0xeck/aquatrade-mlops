"""Atomic file replacement helpers for single-writer local stores."""

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib


def write_json(path, value):
    def sanitize(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {k: sanitize(v) for k, v in item.items()}
        if isinstance(item, list):
            return [sanitize(v) for v in item]
        return item

    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(sanitize(value), stream, indent=2, allow_nan=False, default=str)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_joblib(path: Path, obj: Any) -> None:
    """Atomically serialize an object with joblib via a same-directory temp file and os.replace."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".joblib")
    os.close(descriptor)
    try:
        joblib.dump(obj, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
