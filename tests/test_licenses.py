"""Licence audit of the installed environment (SPEC §7.7).

Each package's *declared* licence is taken from, in order: its SPDX licence expression, its
trove classifiers, its free-text ``License`` metadata field. Native libraries bundled inside
permissively licensed wheels are documented in THIRD_PARTY_LICENSES.md, not audited here.
"""

import json
import re
import subprocess
import sys
from dataclasses import dataclass

import pytest

SOURCES = ("expression", "classifier", "meta")
UNKNOWN = "UNKNOWN"
FORBIDDEN = re.compile(
    r"(?<![a-z])[al]?gpl|(?<![a-z])[me]pl(?![a-z])|general public license|affero|mozilla|eclipse",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PackageLicense:
    """Declared licence of one installed distribution."""

    name: str
    version: str
    declared: str


def _pip_licenses(source: str) -> dict[tuple[str, str], str]:
    out = subprocess.run(
        [sys.executable, "-m", "piplicenses", "--with-system", f"--from={source}", "--format=json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {(p["Name"], p["Version"]): p["License"] for p in json.loads(out)}


def installed_licenses() -> list[PackageLicense]:
    by_source = [_pip_licenses(source) for source in SOURCES]
    packages = []
    for key in sorted(by_source[-1], key=lambda k: k[0].lower()):
        declared = next(
            (src[key] for src in by_source if src.get(key, UNKNOWN) != UNKNOWN), UNKNOWN
        )
        packages.append(PackageLicense(key[0], key[1], declared))
    return packages


@pytest.fixture(scope="module")
def packages() -> list[PackageLicense]:
    return installed_licenses()


@pytest.mark.parametrize(
    "text",
    [
        "GPL-3.0-or-later",
        "GNU General Public License v3 (GPLv3)",
        "LGPLv2+",
        "GNU Affero General Public License",
        "AGPL-3.0",
        "MPL-2.0",
        "Mozilla Public License 2.0 (MPL 2.0)",
        "EPL-2.0",
        "Eclipse Public License",
    ],
)
def test_forbidden_pattern_flags_copyleft(text: str) -> None:
    assert FORBIDDEN.search(text)


@pytest.mark.parametrize(
    "text",
    [
        "MIT",
        "MIT-CMU",
        "BSD License",
        "Simplified BSD",
        "Apache-2.0 OR BSD-2-Clause",
        "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
        "Python Software Foundation License",
        "PSF-2.0",
        "ISC",
        "The Unlicense (Unlicense)",
    ],
)
def test_forbidden_pattern_accepts_permissive(text: str) -> None:
    assert not FORBIDDEN.search(text)


def test_environment_is_audited(packages: list[PackageLicense]) -> None:
    names = {p.name.lower() for p in packages}
    assert {"numpy", "mitsuba", "mujoco-core", "pytest", "pip-licenses"} <= names


def test_no_copyleft_declared(packages: list[PackageLicense]) -> None:
    offenders = [p for p in packages if FORBIDDEN.search(p.declared)]
    assert not offenders, f"copyleft licences declared: {offenders}"
