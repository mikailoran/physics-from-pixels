"""Tests for the command-line entry point: output folders, summary table and exit status."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from pfp import run_demo
from pfp.cameras import Camera
from pfp.config import Config, load_config
from pfp.detect import MISSING, Detection
from pfp.evaluate import Summary, evaluate
from pfp.identify import fit_ballistic
from pfp.run_demo import (
    EXIT_ERROR,
    EXIT_FAILED,
    EXIT_PASSED,
    DemoResult,
    default_out_dir,
    detection_pixels,
    format_summary,
    main,
)
from pfp.sim import simulate
from pfp.triangulate import triangulate

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The default experiment config."""
    return load_config(DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def summary(cfg: Config) -> Summary:
    """Evaluation of exact measurements of the default toss: every check passes."""
    gt = simulate(cfg)
    cameras = [Camera.from_config(c, cfg.cameras.resolution) for c in cfg.cameras.cameras]
    detections = [
        [Detection(True, u, v, 50) for u, v in cam.project(gt.positions)] for cam in cameras
    ]
    tri = triangulate(cameras, detection_pixels(detections))
    fit = fit_ballistic(gt.frame_times, tri.points)
    return evaluate(cfg, gt, cameras, detections, tri, fit, 1e-7)


def failing(summary: Summary) -> Summary:
    """Return ``summary`` with its first check marked failed."""
    first = dataclasses.replace(summary.checks[0], passed=False)
    return dataclasses.replace(summary, checks=(first, *summary.checks[1:]))


def test_default_out_dir_keeps_quick_runs_apart(cfg: Config) -> None:
    assert default_out_dir(cfg, quick=False) == Path("runs") / cfg.name
    assert default_out_dir(cfg, quick=True) == Path("runs") / f"{cfg.name}-quick"


def test_detection_pixels_mark_missed_frames_as_nan() -> None:
    detections = [[Detection(True, 1.0, 2.0, 9), MISSING], [MISSING, Detection(True, 3.0, 4.0, 9)]]
    pixels = detection_pixels(detections)
    assert pixels.shape == (2, 2, 2)
    np.testing.assert_array_equal(pixels[0, 0], [1.0, 2.0])
    np.testing.assert_array_equal(pixels[1, 1], [3.0, 4.0])
    assert np.isnan(pixels[0, 1]).all() and np.isnan(pixels[1, 0]).all()


def test_detection_pixels_keep_their_shape_without_frames() -> None:
    assert detection_pixels([[], []]).shape == (2, 0, 2)


def test_summary_table_lists_every_check_and_the_verdict(summary: Summary) -> None:
    text = format_summary(summary, Path("runs/x"))
    lines = text.splitlines()
    assert lines[0].split() == ["check", "value", "limit", "result"]
    for check in summary.checks:
        row = next(line for line in lines if line.startswith(check.name))
        assert row.endswith("PASS") and f"{check.comparison} {check.limit:.4g}" in row
    assert "Outputs: runs/x" in lines and lines[-1] == "Result: PASS"
    assert all(line == line.rstrip() for line in lines)


def test_summary_table_shows_a_failed_check(summary: Summary) -> None:
    lines = format_summary(failing(summary), Path("out")).splitlines()
    assert next(line for line in lines if line.startswith(summary.checks[0].name)).endswith("FAIL")
    assert lines[-1] == "Result: FAIL"


@pytest.mark.parametrize("passed", [True, False])
def test_main_exit_status_follows_the_checks(
    summary: Summary,
    passed: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = DemoResult(summary if passed else failing(summary), Path("out"))
    calls = []

    def fake_run(config: Path, out: Path | None, *, quick: bool, force: bool) -> DemoResult:
        """Record the arguments and return a canned result."""
        calls.append((config, out, quick, force))
        return result

    monkeypatch.setattr(run_demo, "run", fake_run)
    status = main(["--config", "exp.yaml", "--out", "o", "--quick", "--force"])
    assert status == (EXIT_PASSED if passed else EXIT_FAILED)
    assert calls == [(Path("exp.yaml"), Path("o"), True, True)]
    assert capsys.readouterr().out.rstrip().endswith("PASS" if passed else "FAIL")


def test_main_reports_a_run_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status = main(["--config", str(tmp_path / "missing.yaml")])
    captured = capsys.readouterr()
    assert status == EXIT_ERROR and captured.out == ""
    assert captured.err.startswith("run_demo: error:") and "missing.yaml" in captured.err


def test_main_reports_an_invalid_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "exp.yaml"
    path.write_text("name: [unclosed\n")
    assert main(["--config", str(path)]) == EXIT_ERROR
    assert "invalid YAML" in capsys.readouterr().err


def test_main_requires_a_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code != 0 and "--config" in capsys.readouterr().err


def write_stale_report(out: Path) -> None:
    """Fill ``out`` with an earlier run's report files and one unrelated file."""
    (out / "overlays").mkdir(parents=True)
    (out / "overlays" / "overlay_cam_a_00051.png").write_bytes(b"old")
    (out / "overlays" / "notes.txt").write_text("keep")
    for name in ("summary.json", "trajectory.png", "manifest.json"):
        (out / name).write_text("old")


def report_files(out: Path) -> list[str]:
    """Return the files left in ``out``, relative to it, sorted."""
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def test_stale_report_is_cleared_but_other_files_kept(tmp_path: Path) -> None:
    write_stale_report(tmp_path)
    run_demo._clear_report(tmp_path)
    run_demo._clear_report(tmp_path / "absent")
    assert report_files(tmp_path) == ["overlays/notes.txt"]


@pytest.mark.render
def test_run_reports_a_trajectory_that_cannot_be_fitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def miss_everything(config: Config, frame_paths: list[list[Path]]) -> list[list[Detection]]:
        """Stand-in for `detect_all` that never finds the ball."""
        return [[MISSING] * len(paths) for paths in frame_paths]

    monkeypatch.setattr(run_demo, "detect_all", miss_everything)
    write_stale_report(tmp_path)
    with pytest.raises(ValueError, match="cannot fit the trajectory"):
        run_demo.run(DEFAULT_CONFIG, tmp_path, quick=True)
    left = report_files(tmp_path)
    assert "overlays/notes.txt" in left
    assert not {"summary.json", "trajectory.png", "manifest.json"} & set(left)
    assert not any(name.startswith("overlays/overlay_") for name in left)
