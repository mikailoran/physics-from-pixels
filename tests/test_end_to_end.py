"""End-to-end test (SPEC §7.5): the whole closed loop in ``--quick`` mode in a temp folder."""

import json
from pathlib import Path
from typing import Any

import pytest

from pfp import run_demo
from pfp.config import apply_quick, load_config
from pfp.report import overlay_name, sample_frames

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
MAX_G_REL_ERROR_PCT = 2.0  #: SPEC §7.5

pytestmark = pytest.mark.render


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Output folder of one quick run started from the command line; it must exit 0."""
    out = tmp_path_factory.mktemp("quick")
    status = run_demo.main(["--config", str(DEFAULT_CONFIG), "--out", str(out), "--quick"])
    assert status == run_demo.EXIT_PASSED
    return out


@pytest.fixture(scope="module")
def summary(out_dir: Path) -> dict[str, Any]:
    """The run's ``summary.json``."""
    data: dict[str, Any] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    return data


def test_ball_stays_inside_both_images(summary: dict[str, Any]) -> None:
    assert summary["frames_ball_outside"] == 0


def test_every_frame_is_detected_in_every_camera(summary: dict[str, Any]) -> None:
    assert len(summary["cameras"]) == 2
    assert all(cam["detection_rate"] == 1.0 for cam in summary["cameras"])


def test_gravity_is_recovered(summary: dict[str, Any]) -> None:
    assert summary["g_rel_error_pct"] < MAX_G_REL_ERROR_PCT
    assert summary["passed"] is True


def test_every_output_is_written(out_dir: Path) -> None:
    config = apply_quick(load_config(DEFAULT_CONFIG))
    n_frames = len(json.loads((out_dir / "gt.json").read_text(encoding="utf-8"))["frame_times"])
    for name in ("gt.json", "summary.json", "trajectory.png", "manifest.json"):
        assert (out_dir / name).is_file(), name
    for cam in config.cameras.cameras:
        for stage in ("frames", "degraded"):
            assert len(list((out_dir / stage / cam.name).glob("*.png"))) == n_frames
        for k in sample_frames(n_frames):
            assert (out_dir / "overlays" / overlay_name(cam.name, k)).is_file()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quick"] is True and manifest["config_text"] == DEFAULT_CONFIG.read_text(
        encoding="utf-8"
    )


def test_rerun_reuses_frames_and_reproduces_the_summary(out_dir: Path) -> None:
    frames = sorted((out_dir / "frames").rglob("*.png"))
    mtimes = [p.stat().st_mtime_ns for p in frames]
    first = (out_dir / "summary.json").read_bytes()
    result = run_demo.run(DEFAULT_CONFIG, out_dir, quick=True)
    assert result.summary.passed
    assert [p.stat().st_mtime_ns for p in frames] == mtimes
    assert (out_dir / "summary.json").read_bytes() == first
