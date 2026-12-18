"""Write the run's report: ``summary.json``, the trajectory plot and detection overlays.

Figures use matplotlib's object API (no pyplot state) and are written atomically. Colours
follow one rule across figures: ground truth is blue, measurements orange, the fitted model
aqua. Overlay images use our pixel convention (SPEC §5.2): pixel centres at integers.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from pfp.detect import Detection
from pfp.evaluate import M_TO_MM, Summary, summary_to_json
from pfp.identify import BallisticFit
from pfp.sim import GroundTruth
from pfp.storage import atomic_write_text, atomic_write_with, read_png
from pfp.triangulate import Triangulation

FloatArray = npt.NDArray[np.float64]
ImageU8 = npt.NDArray[np.uint8]

GT_COLOR = "#257de0"  #: ground truth (palette slot 1, blue)
MEASURED_COLOR = "#f47230"  #: measurements: triangulated points, detections (slot 2, orange)
FIT_COLOR = "#00b894"  #: fitted constant-acceleration model (slot 3, aqua)
INK = "#191919"  #: primary text
INK_SECONDARY = "#666666"  #: axis ticks, titles, legend
GRID = "#e7e7e7"  #: hairline gridlines
AXIS = "#c2c2c2"  #: axis spines
SURFACE = "#ffffff"
DPI = 150
LINE_PT = 1.0  #: ~2 px at DPI
MARKER_PT = 4.5  #: ~9 px at DPI
RING_PT = 1.0  #: ~2 px surface ring around markers
FONT_PT = 9
OVERLAY_HALF_PX = 12  #: half size of the zoomed crop around the ball
OVERLAY_SIZE_PX = 2 * OVERLAY_HALF_PX + 1  #: side of the zoomed crop
FIT_SAMPLES = 200  #: points along the fitted curve


def sample_frames(n_frames: int, count: int = 3) -> list[int]:
    """Return up to ``count`` distinct frame indices spread from the first to the last frame.

    Fewer indices come back when there are fewer frames; none for ``n_frames <= 0``.
    """
    if n_frames <= 0:
        return []
    return sorted({round(i * (n_frames - 1) / max(count - 1, 1)) for i in range(count)})


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply the recessive grid, axes and ink colours to ``ax``."""
    ax.set_title(title, color=INK, fontsize=FONT_PT + 1, loc="left")
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=FONT_PT)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=FONT_PT)
    ax.tick_params(colors=INK_SECONDARY, labelsize=FONT_PT - 1, length=0)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.5)


def _save(fig: Figure, path: Path) -> None:
    """Write ``fig`` to ``path`` as PNG, atomically."""
    atomic_write_with(path, lambda tmp: fig.savefig(tmp, format="png", dpi=DPI, facecolor=SURFACE))


def plot_trajectory(
    gt: GroundTruth, triangulation: Triangulation, fit: BallisticFit, path: Path
) -> None:
    """Write the trajectory figure: side views of the paths and the per-frame 3D error.

    The x-z and y-z views show the GT, triangulated and fitted paths (m, world frame); the third
    panel shows the triangulated points' 3D error (mm). Untriangulated frames are gaps.
    """
    measured = triangulation.points
    t_fit = np.linspace(gt.frame_times[0], gt.frame_times[-1], FIT_SAMPLES)
    fitted = fit.position(t_fit)
    errors_mm = np.linalg.norm(measured - gt.positions, axis=1) * M_TO_MM

    fig = Figure(figsize=(12, 4), facecolor=SURFACE, layout="constrained")
    views = fig.subplots(1, 3, width_ratios=[1.2, 1.0, 1.0])
    for ax, axis, label in ((views[0], 0, "x (m)"), (views[1], 1, "y (m)")):
        ax.plot(
            gt.positions[:, axis],
            gt.positions[:, 2],
            color=GT_COLOR,
            lw=LINE_PT,
            label="ground truth",
        )
        ax.plot(
            fitted[:, axis],
            fitted[:, 2],
            color=FIT_COLOR,
            lw=LINE_PT,
            ls=(0, (4, 3)),
            label="fitted model",
        )
        ax.plot(
            measured[:, axis],
            measured[:, 2],
            ls="none",
            marker="o",
            ms=MARKER_PT,
            mfc=MEASURED_COLOR,
            mec=SURFACE,
            mew=RING_PT,
            label="triangulated",
        )
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax, f"Side view ({label[0]}-z)", label, "z (m)")
    # Legend above the panels, so it never covers a path
    fig.legend(
        *views[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
        fontsize=FONT_PT,
        labelcolor=INK_SECONDARY,
    )

    ax = views[2]
    ax.plot(
        gt.frame_times,
        errors_mm,
        color=MEASURED_COLOR,
        lw=LINE_PT,
        marker="o",
        ms=MARKER_PT,
        mec=SURFACE,
        mew=RING_PT,
    )
    ax.set_ylim(bottom=0.0)
    finite = errors_mm[np.isfinite(errors_mm)]
    rms = f"RMS {np.sqrt(np.mean(finite**2)):.2f} mm" if finite.size else "no points"
    _style(ax, f"3D error per frame ({rms})", "t (s)", "error (mm)")
    _save(fig, path)


def crop_start(centre: float, extent: int) -> int:
    """Return the first pixel index of the zoom crop around ``centre`` (px) on one image axis.

    The crop (``OVERLAY_SIZE_PX`` wide) stays inside an axis of ``extent`` pixels when it fits;
    a non-finite ``centre`` gives the crop centred on the image.
    """
    if not np.isfinite(centre):
        centre = (extent - 1) / 2
    return int(np.clip(np.round(centre) - OVERLAY_HALF_PX, 0, max(extent - OVERLAY_SIZE_PX, 0)))


def _mark_centres(ax: Axes, gt_uv: FloatArray, detection: Detection, scale: float) -> None:
    """Mark the projected GT centre (+) and the detected centre (x) on ``ax``, when known."""
    if np.all(np.isfinite(gt_uv)):
        ax.plot(
            *gt_uv,
            ls="none",
            marker="+",
            ms=3 * MARKER_PT * scale,
            mew=2 * LINE_PT * scale,
            color=GT_COLOR,
            label="projected ground truth",
        )
    if detection.found:
        ax.plot(
            detection.u,
            detection.v,
            ls="none",
            marker="x",
            ms=2.4 * MARKER_PT * scale,
            mew=2 * LINE_PT * scale,
            color=MEASURED_COLOR,
            label="detected centre",
        )


def plot_overlay(
    image: ImageU8,
    gt_uv: npt.ArrayLike,
    detection: Detection,
    title: str,
    path: Path,
) -> None:
    """Write one overlay PNG: the frame, and a zoom marking the GT and detected centres.

    Both panels mark the projected GT centre (+) and the detected centre (x); the full frame also
    boxes the zoomed crop. ``gt_uv`` is in pixels (u, v), NaN when the ball centre is behind the
    camera; a missing detection is noted in the caption.
    """
    centre = np.asarray(gt_uv, dtype=np.float64)
    h, w = image.shape[:2]
    left, top = crop_start(centre[0], w), crop_start(centre[1], h)

    fig = Figure(figsize=(9, 3.6), facecolor=SURFACE, layout="constrained")
    full, zoom = fig.subplots(1, 2, width_ratios=[1.6, 1.0])
    full.imshow(image, interpolation="nearest")
    full.add_patch(
        Rectangle(
            (left - 0.5, top - 0.5),
            OVERLAY_SIZE_PX,
            OVERLAY_SIZE_PX,
            fill=False,
            edgecolor=INK,
            linewidth=LINE_PT,
        )
    )
    _mark_centres(full, centre, detection, scale=0.5)
    # Keep the image extent even when a marker lies outside it
    full.set_xlim(-0.5, w - 0.5)
    full.set_ylim(h - 0.5, -0.5)
    full.set_axis_off()
    full.set_title(title, color=INK, fontsize=FONT_PT + 1, loc="left")

    zoom.imshow(image, interpolation="nearest")
    _mark_centres(zoom, centre, detection, scale=1.0)
    zoom.set_xlim(left - 0.5, left + OVERLAY_SIZE_PX - 0.5)
    zoom.set_ylim(top + OVERLAY_SIZE_PX - 0.5, top - 0.5)
    if not np.all(np.isfinite(centre)):
        caption = "Zoom: ball centre behind the camera"
    elif detection.found:
        error = float(np.hypot(detection.u - centre[0], detection.v - centre[1]))
        caption = f"Zoom: detection {error:.2f} px from ground truth"
    else:
        caption = "Zoom: ball not detected"
    _style(zoom, caption, "u (px)", "v (px)")
    zoom.grid(False)
    handles, labels = zoom.get_legend_handles_labels()
    if handles:
        # Legend beside the crop, so it never covers the ball
        zoom.legend(
            handles,
            labels,
            frameon=False,
            fontsize=FONT_PT - 1,
            labelcolor=INK_SECONDARY,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
        )
    _save(fig, path)


def overlay_name(cam_name: str, frame_index: int) -> str:
    """Return the overlay file name for one camera and frame."""
    return f"overlay_{cam_name}_{frame_index:05d}.png"


def plot_overlays(
    frame_paths: Sequence[Path],
    gt_uv: FloatArray,
    detections: Sequence[Detection],
    cam_name: str,
    frame_indices: Sequence[int],
    out_dir: Path,
) -> list[Path]:
    """Write one overlay per frame in ``frame_indices`` for one camera; return their paths.

    ``frame_paths`` (the PNGs detection ran on), ``gt_uv`` (N, 2) projected GT centres in pixels
    (u, v; NaN behind the camera) and ``detections`` are indexed by frame; only the sampled
    frames are read.
    """
    paths = []
    for k in frame_indices:
        path = out_dir / overlay_name(cam_name, k)
        image = read_png(frame_paths[k])
        plot_overlay(image, gt_uv[k], detections[k], f"{cam_name}, frame {k}", path)
        paths.append(path)
    return paths


def write_summary(summary: Summary, path: Path) -> None:
    """Write ``summary.json`` (see `pfp.evaluate.summary_to_json`) to ``path`` atomically."""
    atomic_write_text(path, summary_to_json(summary))
