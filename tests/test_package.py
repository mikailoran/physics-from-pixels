import tomllib
from pathlib import Path

import pfp


def test_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert pfp.__version__ == pyproject["project"]["version"]
