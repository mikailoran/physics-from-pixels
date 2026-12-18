"""Crash-safe file writes, PNG I/O and content keys for cached pipeline stages.

A stage stores the content key of its inputs next to its output; a later run reuses the output
only when the key of its current inputs is identical.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

RGB_CHANNELS = 3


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


def atomic_write_with(path: Path, write: Callable[[Path], object]) -> None:
    """Create ``path`` so readers see either the old file or the complete new one.

    ``write`` receives a temporary path in the same directory, with the same suffix, and must
    create the file there; it is then renamed over ``path``. Parent directories are created as
    needed. On failure the temporary file is removed and ``path`` is untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix)
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically; see `atomic_write_with`."""
    atomic_write_with(path, lambda tmp: tmp.write_bytes(data))


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 ``text`` to ``path`` atomically; see `atomic_write_with`."""
    atomic_write_bytes(path, text.encode("utf-8"))


def write_png(path: Path, image: npt.NDArray[np.uint8]) -> None:
    """Write an (H, W, 3) 8-bit RGB image to ``path`` as PNG, atomically.

    Raises
    ------
    ValueError
        If ``image`` is not an (H, W, 3) uint8 array.
    """
    import mitsuba as mi

    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an (H, W, 3) uint8 image, got {image.dtype} {image.shape}")
    bitmap = mi.Bitmap(np.ascontiguousarray(image))
    atomic_write_with(path, lambda tmp: bitmap.write(str(tmp), mi.Bitmap.FileFormat.PNG))


def read_png(path: Path) -> npt.NDArray[np.uint8]:
    """Read an 8-bit RGB PNG written by `write_png` as an (H, W, 3) uint8 array.

    Raises
    ------
    ValueError
        If the file is not 8-bit RGB.
    """
    import mitsuba as mi

    image = np.array(mi.Bitmap(str(path)))
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"{path}: expected 8-bit RGB, got {image.dtype} {image.shape}")
    return image
