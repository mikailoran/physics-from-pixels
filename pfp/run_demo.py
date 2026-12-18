"""Command-line entry point: run the whole closed loop on one experiment config (SPEC §6.12).

``python -m pfp.run_demo --config configs/toss_basic.yaml`` simulates, renders, degrades,
detects, triangulates, fits and evaluates, writes the report and manifest to the output folder,
then prints a summary table. Exit status: 0 if every acceptance check passes, 1 if one fails,
2 if the run cannot complete.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pfp.cameras import Camera, camera_consistency_error
from pfp.config import Config, apply_quick, parse_config_yaml
from pfp.detect import Detection, detect_ball
from pfp.evaluate import Summary, evaluate
from pfp.identify import fit_ballistic
from pfp.manifest import build_manifest, read_config_source, write_manifest
from pfp.render import render_all, select_variant
from pfp.report import plot_overlays, plot_trajectory, sample_frames, write_summary
from pfp.sensor import degrade_all
from pfp.sim import load_or_simulate
from pfp.storage import read_png
from pfp.triangulate import triangulate

logger = logging.getLogger("pfp.run_demo")  # not __name__: that is __main__ under -m

RUNS_DIR = Path("runs")  #: default parent of output folders, relative to the working directory
QUICK_SUFFIX = "-quick"  #: added to the default folder name of a ``--quick`` run
GT_FILE = "gt.json"
FRAMES_DIR = "frames"  #: rendered frames, ``<camera>/<frame>.png``
DEGRADED_DIR = "degraded"  #: frames after the sensor model; detection reads these
OVERLAYS_DIR = "overlays"
SUMMARY_FILE = "summary.json"
TRAJECTORY_FILE = "trajectory.png"
MANIFEST_FILE = "manifest.json"
OVERLAY_GLOB = "overlay_*.png"  #: matches `pfp.report.overlay_name`
EXIT_PASSED = 0
EXIT_FAILED = 1  #: an acceptance check (SPEC §7.6) failed
EXIT_ERROR = 2  #: the run could not complete

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class DemoResult:
    """A completed run: its evaluation and the folder holding its outputs."""

    summary: Summary
    out_dir: Path


def default_out_dir(config: Config, *, quick: bool) -> Path:
    """Return ``runs/<name>``, or ``runs/<name>-quick`` so quick runs keep their own cache."""
    return RUNS_DIR / (config.name + (QUICK_SUFFIX if quick else ""))


def detect_all(config: Config, frame_paths: Sequence[Sequence[Path]]) -> list[list[Detection]]:
    """Detect the ball in every frame of ``frame_paths`` ([camera][frame]), same layout."""
    return [[detect_ball(read_png(path), config) for path in paths] for paths in frame_paths]


def detection_pixels(detections: Sequence[Sequence[Detection]]) -> FloatArray:
    """Return detected centres as a (V, N, 2) pixel array (u, v), NaN where the ball was missed."""
    return np.array(
        [[(d.u, d.v) if d.found else (np.nan, np.nan) for d in dets] for dets in detections],
        dtype=np.float64,
    ).reshape(len(detections), -1, 2)


def _clear_report(out_dir: Path) -> None:
    """Delete the report files of an earlier run, so a failed run leaves none behind."""
    for name in (SUMMARY_FILE, TRAJECTORY_FILE, MANIFEST_FILE):
        (out_dir / name).unlink(missing_ok=True)
    for path in (out_dir / OVERLAYS_DIR).glob(OVERLAY_GLOB):
        path.unlink()


def run(
    config_path: Path, out_dir: Path | None = None, *, quick: bool = False, force: bool = False
) -> DemoResult:
    """Run the closed loop on the config at ``config_path`` and write every output.

    ``out_dir`` defaults to `default_out_dir`. Ground truth and frames are reused when their
    inputs are unchanged; ``force`` recomputes both. ``quick`` applies `apply_quick`. The
    previous run's report files are deleted first, so a failed run leaves none behind.

    Raises
    ------
    ValueError
        If the config is invalid, a stage rejects its input, or too few frames were
        triangulated to fit the trajectory.
    OSError
        If a file cannot be read or written.
    RuntimeError
        If no configured Mitsuba variant can be used.
    """
    started_at = datetime.now(UTC)
    source = read_config_source(config_path)
    config = parse_config_yaml(source.text, source.path)
    if quick:
        config = apply_quick(config)
    out = out_dir if out_dir is not None else default_out_dir(config, quick=quick)
    logger.info("Output folder: %s", out)
    _clear_report(out)

    variant = select_variant(config.render.variants)
    resolution = config.cameras.resolution
    # np.max keeps a NaN error, so the consistency check fails instead of skipping it
    ray_error = float(
        np.max([camera_consistency_error(c, resolution) for c in config.cameras.cameras])
    )
    gt = load_or_simulate(config, out / GT_FILE, force=force).gt
    rendered = render_all(config, gt.positions, out / FRAMES_DIR, force=force)
    degraded = degrade_all(config, rendered.frame_paths, out / DEGRADED_DIR)

    detections = detect_all(config, degraded)
    cameras = [Camera.from_config(c, resolution) for c in config.cameras.cameras]
    for cam, dets in zip(cameras, detections, strict=True):
        logger.info("Detections %s: %d/%d frames", cam.name, sum(d.found for d in dets), len(dets))
    triangulation = triangulate(cameras, detection_pixels(detections))
    try:
        fit = fit_ballistic(gt.frame_times, triangulation.points)
    except ValueError as exc:
        raise ValueError(f"cannot fit the trajectory: {exc}") from exc
    summary = evaluate(config, gt, cameras, detections, triangulation, fit, ray_error)

    write_summary(summary, out / SUMMARY_FILE)
    plot_trajectory(gt, triangulation, fit, out / TRAJECTORY_FILE)
    sampled = sample_frames(len(gt.frame_times))
    for cam, paths, dets in zip(cameras, degraded, detections, strict=True):
        plot_overlays(paths, cam.project(gt.positions), dets, cam.name, sampled, out / OVERLAYS_DIR)
    manifest = build_manifest(
        source,
        config,
        quick=quick,
        variant=variant,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    write_manifest(manifest, out / MANIFEST_FILE)
    return DemoResult(summary, out)


def format_summary(summary: Summary, out_dir: Path) -> str:
    """Return the table printed at the end of a run: each acceptance check, then the verdict."""
    rows = [("check", "value", "limit", "result")]
    rows += [
        (
            check.name,
            f"{check.value:.4g}",
            f"{check.comparison} {check.limit:.4g}",
            "PASS" if check.passed else "FAIL",
        )
        for check in summary.checks
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    lines += [
        "",
        f"g estimate: {summary.g_est:.4f} m/s^2 (true {summary.g_true:.4f})",
        f"Outputs: {out_dir}",
        f"Result: {'PASS' if summary.passed else 'FAIL'}",
    ]
    return "\n".join(line.rstrip() for line in lines)


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser (SPEC §6.12)."""
    parser = argparse.ArgumentParser(
        prog="python -m pfp.run_demo", description="Run one virtual experiment end to end."
    )
    parser.add_argument("--config", type=Path, required=True, help="experiment YAML file")
    parser.add_argument(
        "--out", type=Path, help="output folder (default: runs/<name>, runs/<name>-quick)"
    )
    parser.add_argument(
        "--force", action="store_true", help="simulate and render again even if unchanged"
    )
    parser.add_argument(
        "--quick", action="store_true", help="320x240, 30 fps, 4 spp for fast checks"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the demo from command-line arguments and print its summary; return the exit status."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        result = run(args.config, args.out, quick=args.quick, force=args.force)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"run_demo: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(format_summary(result.summary, result.out_dir))
    return EXIT_PASSED if result.summary.passed else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
