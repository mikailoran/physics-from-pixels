"""Licence audit of the installed environment (SPEC §7.7).

Each package's *declared* licence is taken from, in order: its SPDX licence expression, its
trove classifiers, its free-text ``License`` metadata field. Every part of it must belong to a
permissive family and none may be copyleft. A package declaring none (UNKNOWN) passes only if
THIRD_PARTY_LICENSES.md lists it at its exact version with a hand-verified permissive licence.
That file's package table must match the installed environment. Native libraries bundled
inside permissively licensed wheels are documented there, not audited here.
"""

import json
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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
LICENSES_DOC = Path(__file__).parents[1] / "THIRD_PARTY_LICENSES.md"
PACKAGES_HEADING = "## Installed packages"
UNKNOWN_HEADING = "## Packages without a declared licence"
TABLE_HEADER_ROWS = 2  # column names, then the |---| separator
NAME_SEPARATORS = re.compile(r"[-_.]+")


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


def table_rows(markdown: str, heading: str) -> list[list[str]]:
    """Return the cells of each data row of the table in the ``heading`` section.

    Raises
    ------
    ValueError
        If ``heading`` is not a line of ``markdown``.
    """
    lines = markdown.splitlines()
    rows = []
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows[TABLE_HEADER_ROWS:]


def normalise(name: str) -> str:
    """Return a distribution name in PEP 503 form: ``Foo_Bar.baz`` becomes ``foo-bar-baz``."""
    return NAME_SEPARATORS.sub("-", name).lower()


def allowlist(markdown: str) -> dict[tuple[str, str], str]:
    """Return ``{(normalised name, version): verified licence}`` for UNKNOWN packages."""
    return {(normalise(r[0]), r[1]): r[2] for r in table_rows(markdown, UNKNOWN_HEADING)}


def effective_licence(package: PackageLicense, verified: Mapping[tuple[str, str], str]) -> str:
    """Return the declared licence, or the hand-verified one for an allowlisted UNKNOWN."""
    if package.declared != UNKNOWN:
        return package.declared
    return verified.get((normalise(package.name), package.version), UNKNOWN)


def package_table(packages: list[PackageLicense]) -> str:
    """Return the expected package table rows (without URLs), for a failure message."""
    return "\n".join(f"| {p.name} | {p.version} | {p.declared} |" for p in packages)


@pytest.fixture(scope="module")
def doc() -> str:
    """Text of THIRD_PARTY_LICENSES.md."""
    return LICENSES_DOC.read_text(encoding="utf-8")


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


SAMPLE_DOC = f"""{PACKAGES_HEADING}

| Package | Version | Licence | Source |
|---|---|---|---|
| numpy | 2.5.5 | BSD License | https://numpy.org |

{UNKNOWN_HEADING}

| Package | Version | Verified licence | Checked against |
|---|---|---|---|
| Quiet.Pkg | 1.0 | MIT | LICENSE in sdist |
| bad-pkg | 2.0 | GPL-3.0-only | COPYING |

## Next section

| not | a | data | row |
"""


def test_table_rows_stop_at_the_next_section() -> None:
    assert table_rows(SAMPLE_DOC, PACKAGES_HEADING) == [
        ["numpy", "2.5.5", "BSD License", "https://numpy.org"]
    ]
    assert len(table_rows(SAMPLE_DOC, UNKNOWN_HEADING)) == 2


def test_missing_section_is_an_error() -> None:
    with pytest.raises(ValueError):
        table_rows("# Title\n", UNKNOWN_HEADING)


@pytest.mark.parametrize(
    ("package", "expected"),
    [
        (PackageLicense("numpy", "2.5.5", "BSD License"), "BSD License"),
        (PackageLicense("quiet_pkg", "1.0", UNKNOWN), "MIT"),
        (PackageLicense("quiet-pkg", "1.1", UNKNOWN), UNKNOWN),
        (PackageLicense("other", "1.0", UNKNOWN), UNKNOWN),
        (PackageLicense("bad-pkg", "2.0", UNKNOWN), "GPL-3.0-only"),
    ],
    ids=["declared", "allowlisted", "other-version", "unlisted", "copyleft-verified"],
)
def test_unknown_licence_needs_an_exact_allowlist_entry(
    package: PackageLicense, expected: str
) -> None:
    assert effective_licence(package, allowlist(SAMPLE_DOC)) == expected


def test_declared_licences_are_permissive(packages: list[PackageLicense], doc: str) -> None:
    verified = allowlist(doc)
    offenders = [p for p in packages if not is_permissive(effective_licence(p, verified))]
    assert not offenders, (
        f"licences outside the permissive families, or UNKNOWN and not verified in "
        f"{LICENSES_DOC.name}: {offenders}"
    )


def test_allowlist_holds_only_installed_unknown_packages(
    packages: list[PackageLicense], doc: str
) -> None:
    unknown = {(normalise(p.name), p.version) for p in packages if p.declared == UNKNOWN}
    stale = set(allowlist(doc)) - unknown
    assert not stale, f"{LICENSES_DOC.name} lists packages that are not installed UNKNOWNs: {stale}"


def test_package_table_matches_the_environment(packages: list[PackageLicense], doc: str) -> None:
    documented = {(r[0], r[1], r[2]) for r in table_rows(doc, PACKAGES_HEADING)}
    installed = {(p.name, p.version, p.declared) for p in packages}
    assert documented == installed, (
        f"{LICENSES_DOC.name} is out of date; expected these rows (add each Source URL):\n"
        + package_table(packages)
    )
