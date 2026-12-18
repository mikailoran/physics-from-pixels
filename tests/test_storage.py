from pathlib import Path

import pytest

from pfp import storage
from pfp.storage import atomic_write_bytes, atomic_write_text, content_key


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
