"""Crash-safe file writes and content keys for cached pipeline stages.

A stage stores the content key of its inputs next to its output; a later run reuses the output
only when the key of its current inputs is identical.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def content_key(payload: Any) -> str:
    """Return the SHA-256 hex digest of ``payload``'s canonical JSON form.

    ``payload`` must be JSON-serialisable (dicts, lists, tuples, str, int, finite float). Keys
    are sorted and floats written in shortest round-trip form, so equal inputs give equal keys
    in every process.

    Raises
    ------
    ValueError
        If ``payload`` contains NaN or infinity.
    """
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers see either the old file or the complete new one.

    The bytes go to a temporary file in the same directory, which is then renamed over
    ``path``. Parent directories are created as needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 ``text`` to ``path`` atomically; see `atomic_write_bytes`."""
    atomic_write_bytes(path, text.encode("utf-8"))
