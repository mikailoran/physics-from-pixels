"""Record what a run used, so it can be reproduced: the ``manifest.json`` file (SPEC §6.11).

The manifest holds the config file verbatim with its SHA-256, the seed, whether ``--quick``
overrode the config, the Mitsuba variant, the Python and library versions, the run's start and
end times (UTC) and the source tree's git commit when there is one.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pfp.config import Config
from pfp.storage import atomic_write_text

#: Distributions whose versions are recorded: direct runtime dependencies, plus drjit
#: (Mitsuba's JIT backend)
RECORDED_DISTRIBUTIONS = (
    "drjit",
    "matplotlib",
    "mitsuba",
    "mujoco-core",
    "numpy",
    "PyYAML",
    "scipy",
)
SOURCE_ROOT = Path(__file__).resolve().parents[1]  #: the checkout this package runs from
GIT_TIMEOUT_S = 10.0  #: s, limit for the local `git rev-parse` call


@dataclass(frozen=True)
class ConfigSource:
    """A config file read once: its path, verbatim text and SHA-256 of its bytes.

    Made by `read_config_source`; parse ``text`` with `pfp.config.parse_config_yaml` so the
    run uses exactly the text the manifest records.
    """

    path: str
    text: str
    sha256: str  #: hex digest of the file's bytes, as ``sha256sum`` prints it


@dataclass(frozen=True)
class Manifest:
    """Everything needed to reproduce a run; written as ``manifest.json``."""

    config_path: str
    config_sha256: str
    config_text: str  #: the config file, verbatim
    quick: bool  #: ``--quick`` replaced resolution, fps and spp (see `pfp.config.apply_quick`)
    seed: int
    mitsuba_variant: str
    python_version: str
    library_versions: dict[str, str | None]  #: distribution -> version; None if not installed
    started_at: str  #: ISO 8601, UTC
    finished_at: str  #: ISO 8601, UTC
    git_commit: str | None  #: HEAD of the source checkout; None outside a git checkout


def read_config_source(path: Path) -> ConfigSource:
    """Read a config file once, keeping its text verbatim and hashing its bytes.

    Raises
    ------
    OSError
        If the file cannot be read.
    UnicodeDecodeError
        If the file is not UTF-8.
    """
    raw = path.read_bytes()
    return ConfigSource(str(path), raw.decode("utf-8"), hashlib.sha256(raw).hexdigest())


def library_versions() -> dict[str, str | None]:
    """Return the installed version of each `RECORDED_DISTRIBUTIONS` entry, None if missing."""
    versions: dict[str, str | None] = {}
    for name in RECORDED_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit(source_root: Path = SOURCE_ROOT) -> str | None:
    """Return the HEAD commit hash of the git checkout at ``source_root``, if there is one.

    None when ``source_root`` is not the top of a git checkout, has no commits, or git is not
    installed. Inherited ``GIT_*`` variables are ignored. Only reads local state: no network.
    """
    if not (source_root / ".git").exists():
        return None
    # Drop inherited GIT_* variables (e.g. GIT_DIR) so git reads source_root only
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            cwd=source_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def _utc_iso(moment: datetime) -> str:
    """Return ``moment`` as an ISO 8601 UTC string (naive times are taken as local time)."""
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def build_manifest(
    source: ConfigSource,
    config: Config,
    *,
    quick: bool,
    variant: str,
    started_at: datetime,
    finished_at: datetime,
) -> Manifest:
    """Collect the run's manifest; ``config`` is the config the run used, parsed from ``source``."""
    return Manifest(
        config_path=source.path,
        config_sha256=source.sha256,
        config_text=source.text,
        quick=quick,
        seed=config.seed,
        mitsuba_variant=variant,
        python_version=platform.python_version(),
        library_versions=library_versions(),
        started_at=_utc_iso(started_at),
        finished_at=_utc_iso(finished_at),
        git_commit=git_commit(),
    )


def manifest_to_json(manifest: Manifest) -> str:
    """Return the ``manifest.json`` text."""
    return json.dumps(dataclasses.asdict(manifest), indent=2) + "\n"


def write_manifest(manifest: Manifest, path: Path) -> None:
    """Write ``manifest.json`` to ``path`` atomically."""
    atomic_write_text(path, manifest_to_json(manifest))
