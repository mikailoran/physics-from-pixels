"""Licence audit of the installed environment (SPEC §7.7).

Each package's *declared* licence is taken from, in order: its SPDX licence expression, its
trove classifiers, its free-text ``License`` metadata field. Every part of it must belong to a
permissive family and none may be copyleft. Native libraries bundled inside permissively
licensed wheels are documented in THIRD_PARTY_LICENSES.md, not audited here.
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
    r"(?<![a-z])[al]?gpl|(?<![a-z])[me]pl(?![a-uw-z])|general public license|affero|mozilla"
    r"|eclipse",
    re.IGNORECASE,
)
PERMISSIVE = re.compile(
    r"\bmit\b|\bbsd\b|0bsd|apache|\bisc\b|zlib|\bpsf\b|python software foundation|cc0"
    r"|public domain|unlicense|\bhpnd\b",
    re.IGNORECASE,
)
PART_SEPARATORS = re.compile(r"\s+(?:AND|OR|WITH)\s+|;|,")


@dataclass(frozen=True)
class PackageLicense:
    """Declared licence of one installed distribution."""

    name: str
    version: str
    declared: str


def _pip_licenses(source: str) -> dict[tuple[str, str], str]:
    """Return ``{(name, version): licence}`` as pip-licenses reads it from ``source``."""
    out = subprocess.run(
        [sys.executable, "-m", "piplicenses", "--with-system", f"--from={source}", "--format=json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {(p["Name"], p["Version"]): p["License"] for p in json.loads(out)}


def installed_licenses() -> list[PackageLicense]:
    """Return the declared licence of every installed package; UNKNOWN when none is declared."""
    by_source = [_pip_licenses(source) for source in SOURCES]
    packages = []
    for key in sorted(by_source[-1], key=lambda k: k[0].lower()):
        declared = next(
            (src[key] for src in by_source if src.get(key, UNKNOWN) != UNKNOWN), UNKNOWN
        )
        packages.append(PackageLicense(key[0], key[1], declared))
    return packages


def is_permissive(declared: str) -> bool:
    """Return True when every part of a declared licence is permissive and none is copyleft."""
    parts = [p.strip(" ()") for p in PART_SEPARATORS.split(declared) if p.strip(" ()")]
    return bool(parts) and all(PERMISSIVE.search(p) and not FORBIDDEN.search(p) for p in parts)


@pytest.fixture(scope="module")
def packages() -> list[PackageLicense]:
    """Declared licences of the current environment, computed once per module."""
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
        "MPLv2",
        "Mozilla Public License 2.0 (MPL 2.0)",
        "EPL-2.0",
        "EPLv1",
        "Eclipse Public License",
    ],
)
def test_forbidden_pattern_flags_copyleft(text: str) -> None:
    assert FORBIDDEN.search(text)
    assert not is_permissive(text)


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
def test_permissive_licences_accepted(text: str) -> None:
    assert not FORBIDDEN.search(text)
    assert is_permissive(text)


@pytest.mark.parametrize(
    "text",
    ["EUPL-1.2", "CDDL-1.0", "CECILL-2.1", "SSPL-1.0", "CC-BY-SA-4.0", "MIT OR CDDL-1.0", UNKNOWN],
)
def test_unlisted_licences_rejected(text: str) -> None:
    assert not is_permissive(text)


def test_environment_is_audited(packages: list[PackageLicense]) -> None:
    names = {p.name.lower() for p in packages}
    assert {"numpy", "mitsuba", "mujoco-core", "pytest", "pip-licenses"} <= names


def test_no_copyleft_declared(packages: list[PackageLicense]) -> None:
    offenders = [p for p in packages if FORBIDDEN.search(p.declared)]
    assert not offenders, f"copyleft licences declared: {offenders}"


def test_declared_licences_are_permissive(packages: list[PackageLicense]) -> None:
    offenders = [p for p in packages if not is_permissive(p.declared)]
    assert not offenders, f"licences outside the permissive families: {offenders}"
