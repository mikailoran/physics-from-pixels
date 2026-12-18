"""Tests for the run manifest: config source, versions, git commit and the JSON file."""

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pfp.config import load_config, parse_config_yaml
from pfp.manifest import (
    RECORDED_DISTRIBUTIONS,
    SOURCE_ROOT,
    Manifest,
    build_manifest,
    git_commit,
    library_versions,
    manifest_to_json,
    read_config_source,
    write_manifest,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
COMMIT_HASH = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")
START = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def git(repo: Path, *args: str) -> str:
    """Run a local git command in ``repo`` and return its output.

    Inherited ``GIT_*`` variables (set when tests run inside a git hook) are dropped, and hooks,
    signing and the user's identity are overridden, so only ``repo`` is touched.
    """
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            *args,
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_manifest(**overrides: object) -> Manifest:
    """Build the default config's manifest, with ``build_manifest`` keywords overridden."""
    source = read_config_source(DEFAULT_CONFIG)
    kwargs: dict[str, object] = {
        "quick": False,
        "variant": "scalar_rgb",
        "started_at": START,
        "finished_at": START + timedelta(seconds=42),
    }
    kwargs.update(overrides)
    return build_manifest(source, parse_config_yaml(source.text), **kwargs)  # type: ignore[arg-type]


def test_config_source_is_verbatim_and_hashed_as_bytes(tmp_path: Path) -> None:
    raw = DEFAULT_CONFIG.read_bytes().replace(b"\n", b"\r\n") + "# café\r\n".encode()
    path = tmp_path / "exp.yaml"
    path.write_bytes(raw)
    source = read_config_source(path)
    assert source.path == str(path)
    assert source.text.encode("utf-8") == raw
    assert source.sha256 == hashlib.sha256(raw).hexdigest()
    assert parse_config_yaml(source.text) == load_config(DEFAULT_CONFIG)


def test_config_source_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "exp.yaml"
    path.write_bytes(b"name: \xff\n")
    with pytest.raises(UnicodeDecodeError):
        read_config_source(path)


def test_library_versions_match_the_installed_distributions() -> None:
    versions = library_versions()
    assert tuple(versions) == RECORDED_DISTRIBUTIONS
    assert versions["numpy"] == np.__version__
    assert all(versions[name] == importlib.metadata.version(name) for name in versions)


def test_missing_distribution_is_recorded_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pfp.manifest.RECORDED_DISTRIBUTIONS", ("numpy", "not-a-real-dist"))
    assert library_versions() == {"numpy": np.__version__, "not-a-real-dist": None}


def test_git_commit_reads_head_of_a_checkout(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    assert git_commit(tmp_path) is None  # no commits yet
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "init")
    assert git_commit(tmp_path) == git(tmp_path, "rev-parse", "HEAD")


def test_git_commit_ignores_inherited_git_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ours, other = tmp_path / "ours", tmp_path / "other"
    for repo, message in ((ours, "ours"), (other, "other")):
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "commit", "-q", "--allow-empty", "-m", message)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    assert git_commit(ours) == git(ours, "rev-parse", "HEAD") != git(other, "rev-parse", "HEAD")


def test_git_commit_is_none_outside_a_checkout_root(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "init")
    inner = tmp_path / "pkg"
    inner.mkdir()
    assert git_commit(inner) is None


def test_git_commit_is_none_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "init")
    monkeypatch.setenv("PATH", str(tmp_path / "no-bin"))
    assert git_commit(tmp_path) is None


def test_git_commit_is_none_when_git_hangs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".git").mkdir()

    def hang(*args: object, **kwargs: object) -> None:
        """Stand-in for ``subprocess.run`` that always times out."""
        raise subprocess.TimeoutExpired("git", 1.0)

    monkeypatch.setattr("pfp.manifest.subprocess.run", hang)
    assert git_commit(tmp_path) is None


def test_manifest_records_the_run() -> None:
    manifest = make_manifest(quick=True, variant="llvm_ad_rgb")
    config = load_config(DEFAULT_CONFIG)
    assert manifest.config_path == str(DEFAULT_CONFIG)
    assert manifest.config_text == DEFAULT_CONFIG.read_text(encoding="utf-8")
    assert manifest.config_sha256 == hashlib.sha256(DEFAULT_CONFIG.read_bytes()).hexdigest()
    assert manifest.quick is True and manifest.mitsuba_variant == "llvm_ad_rgb"
    assert manifest.seed == config.seed
    assert manifest.python_version == platform.python_version()
    assert manifest.library_versions == library_versions()
    assert manifest.started_at == "2026-01-02T03:04:05+00:00"
    assert manifest.finished_at == "2026-01-02T03:04:47+00:00"
    assert manifest.git_commit == git_commit(SOURCE_ROOT)
    assert manifest.git_commit is None or COMMIT_HASH.fullmatch(manifest.git_commit)


def test_manifest_times_are_converted_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    manifest = make_manifest(started_at=datetime(2026, 1, 2, 5, 4, 5, tzinfo=plus_two))
    assert manifest.started_at == "2026-01-02T03:04:05+00:00"


def test_manifest_file_round_trips(tmp_path: Path) -> None:
    manifest = make_manifest()
    path = tmp_path / "manifest.json"
    write_manifest(manifest, path)
    text = path.read_text(encoding="utf-8")
    assert text == manifest_to_json(manifest) and text.endswith("}\n")
    assert Manifest(**json.loads(text)) == manifest
