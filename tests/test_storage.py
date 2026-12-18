import os
import stat
from pathlib import Path

import numpy as np
import pytest

from pfp import storage
from pfp.storage import atomic_write_bytes, atomic_write_text, content_key, read_png, write_png


def test_atomic_write_creates_parents_and_replaces(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "out.txt"
    atomic_write_text(path, "first")
    atomic_write_text(path, "second")
    assert path.read_text() == "second"
    assert sorted(p.name for p in path.parent.iterdir()) == ["out.txt"]


def test_failed_write_keeps_old_file_and_leaves_no_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "out.bin"
    atomic_write_bytes(path, b"old")

    def broken_replace(src: str, dst: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(storage.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(path, b"new")
    assert path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.bin"]


def test_atomic_write_uses_hidden_tmp_name_and_usual_mode(tmp_path: Path) -> None:
    seen: list[Path] = []

    def write(tmp: Path) -> None:
        """Record the temporary path, then write to it."""
        seen.append(tmp)
        tmp.write_bytes(b"x")

    storage.atomic_write_with(tmp_path / "frame.png", write)
    assert seen[0].name.startswith(".frame.png.") and seen[0].suffix == ".tmp"
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE((tmp_path / "frame.png").stat().st_mode) == 0o666 & ~umask


def test_atomic_write_flushes_before_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        """Record the flush, then do it."""
        calls.append("fsync")
        real_fsync(fd)

    def replace(src: str, dst: str) -> None:
        """Record the rename, then do it."""
        calls.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(storage.os, "fsync", fsync)
    monkeypatch.setattr(storage.os, "replace", replace)
    atomic_write_bytes(tmp_path / "out.bin", b"data")
    assert calls == ["fsync", "replace"]


def test_content_key_is_canonical_and_stable() -> None:
    a = {"b": [1, 2.5, (3, "x")], "a": {"z": 0.1, "y": None}}
    b = {"a": {"y": None, "z": 0.1}, "b": [1, 2.5, [3, "x"]]}
    assert content_key(a) == content_key(b)
    assert content_key({"x": 0.1}) != content_key({"x": 0.1000000000000001})
    # Pinned digest: a change here silently invalidates (or wrongly reuses) every cache.
    assert content_key({"a": 1}) == (
        "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
    )


def test_content_key_rejects_nan() -> None:
    with pytest.raises(ValueError, match="Out of range float"):
        content_key({"x": float("nan")})


def test_png_round_trip_is_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    path = tmp_path / "f" / "00001.png"
    write_png(path, image)
    np.testing.assert_array_equal(read_png(path), image)
    assert [p.name for p in path.parent.iterdir()] == ["00001.png"]


@pytest.mark.parametrize("bad", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)])
def test_write_png_rejects_non_rgb8(tmp_path: Path, bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="uint8 image"):
        write_png(tmp_path / "x.png", bad)


def test_read_png_rejects_non_rgb(tmp_path: Path) -> None:
    import mitsuba as mi

    mi.Bitmap(np.zeros((3, 3, 4), np.uint8)).write(str(tmp_path / "rgba.png"))
    with pytest.raises(ValueError, match="expected 8-bit RGB"):
        read_png(tmp_path / "rgba.png")


@pytest.mark.parametrize("content", [None, b"not a png", b"\x89PNG\r\n\x1a\n\x00\x00"])
def test_read_png_reports_missing_or_corrupt_file_as_value_error(
    tmp_path: Path, content: bytes | None
) -> None:
    path = tmp_path / "00000.png"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(ValueError, match="cannot read PNG"):
        read_png(path)
