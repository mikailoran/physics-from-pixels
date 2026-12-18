# Architecture

Physics from Pixels runs one closed loop: simulate a toss, render it from calibrated cameras,
degrade the images, measure the ball, identify its motion, and compare every estimate with the
exact ground truth. The rendered output is a set of virtual experiments with exact ground
truth, used to test this project's own classical estimation algorithms.

## Modules

| Module | Role | Writes files |
|---|---|---|
| `pfp/config.py` | YAML config to typed, validated dataclasses; `--quick` settings | no |
| `pfp/cameras.py` | Pinhole camera model (K, R, t), projection, ray directions; Mitsuba sensor built from the same values and the consistency check against it | no |
| `pfp/sim.py` | MuJoCo free-flight toss sampled at the frame times; `gt.json` cache | `gt.json` |
| `pfp/render.py` | Mitsuba scene per frame, linear to sRGB, resumable `render_all` | `frames/` |
| `pfp/sensor.py` | Seeded Gaussian noise in 8-bit units | `degraded/` |
| `pfp/detect.py` | Colour membership mask, largest component, weighted centroid | no |
| `pfp/triangulate.py` | Normalised DLT, then Levenberg–Marquardt refinement of reprojection error | no |
| `pfp/identify.py` | Linear least-squares constant-acceleration fit: p0, v0, a, g | no |
| `pfp/evaluate.py` | Metrics against ground truth and the SPEC §7.6 checks | no |
| `pfp/report.py` | `summary.json`, trajectory figure, detection overlays | report files |
| `pfp/manifest.py` | Config text and hash, versions, times, git commit | `manifest.json` |
| `pfp/storage.py` | Atomic writes, PNG read/write, content keys | (helpers) |
| `pfp/run_demo.py` | Command line: runs the stages in order, prints the summary | (via stages) |

Computation is in pure functions; file I/O is confined to the modules marked above
(SPEC §12.7).

## Data flow

```
configs/<name>.yaml
  │  read once, hashed                          manifest.json  ◄── versions, times, commit
  ▼
Config ──► sim.load_or_simulate ──► GroundTruth ─────────────────────────────┐  gt.json
  │                                    │ positions (N, 3)                    │
  │                                    ▼                                     │
  │                         render.render_all ──► frames/<cam>/NNNNN.png      │
  │                                    ▼                                     │
  │                         sensor.degrade_all ──► degraded/<cam>/NNNNN.png   │
  │                                    ▼                                     │
  │                         detect.detect_ball ──► Detection per camera/frame │
  │                                    ▼                                     │
  │                       triangulate.triangulate ──► points (N, 3)          │
  │                                    ▼                                     │
  │                       identify.fit_ballistic ──► p0, v0, a, g            │
  │                                    ▼                                     ▼
  └─ cameras.camera_consistency_error ──► evaluate.evaluate ◄── ground truth
                                             ▼
                          summary.json, trajectory.png, overlays/
```

## Conventions (SPEC §5)

- **World:** right-handed, z up, metres, seconds; gravity (0, 0, −9.81) m/s².
- **Camera:** OpenCV frame (x right, y down, z forward); `x_cam = R · x_world + t`;
  `K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]`, square pixels, no distortion. Cameras are given
  by position, look-at target, up vector, horizontal field of view and resolution.
- **Pixels:** continuous coordinates with pixel centres at integers; the image spans
  [−0.5, W − 0.5] × [−0.5, H − 0.5].
- **Mitsuba:** the `perspective` sensor is built from the same config values (`fov_axis`
  `x`, `look_at` transform). A pixel (u, v) maps to Mitsuba's normalised film position
  ((u + 0.5) / W, (v + 0.5) / H); no axis flip is needed. This mapping was established by
  test, not assumed: `tests/test_cameras.py` (SPEC §7.1) requires Mitsuba's rays to match
  ours within 1e-5 rad (measured: under 1e-7 rad), and every run repeats the check.
- **Time:** frame k is at t_k = k / fps; both cameras share a global shutter; no motion blur.

## Output files

A run writes to `runs/<name>` (`runs/<name>-quick` with `--quick`):

| Path | Content |
|---|---|
| `gt.json` | `frame_times` (s), `positions` (m, world, one row per frame), `launch` position and velocity, `gravity`, `timestep`, `fps`, integrator, frame sampling, MuJoCo version, and the `cache_key` of its inputs |
| `frames/<camera>/NNNNN.png` | Rendered 8-bit sRGB frames, five-digit frame index; `keys.json` maps each file to its content key |
| `degraded/<camera>/NNNNN.png` | The same frames after the sensor model; detection reads these |
| `summary.json` | Per-camera detection rate, detection error (px) and bias, reprojection RMS; 3D error RMS and max (mm); fitted `p0`, `v0`, `a` and the errors of `p0` (mm) and `v0` (mm/s); `g_est`, `g_true`, relative error; angle of `a` to −z; frames with the ball outside an image; camera ray error; every check (name, value, comparison, limit, passed) and the overall `passed`. Undefined values are `null` |
| `trajectory.png` | x–z and y–z views of ground truth, triangulated points and fit, plus per-frame 3D error |
| `overlays/overlay_<camera>_NNNNN.png` | Three frames per camera with the projected GT centre and the detected centre |
| `manifest.json` | Config path, verbatim text and SHA-256; `quick`; seed; Mitsuba variant; Python and library versions; start and end times (UTC); git commit |

## Resumable rendering

Ground truth and frames are cached by content: each stores a SHA-256 key of exactly the inputs
that affect it. A frame is rendered again only when its PNG is missing or its key differs.
Keys are written after the PNG, and an old key is removed before its PNG is overwritten, so a
run stopped at any point resumes where it left off. Stale frames and camera folders are
removed. `--force` ignores both caches. Details are under "Stage caching" below.

## Adding an experiment

1. Copy `configs/toss_basic.yaml` to `configs/<new>.yaml` and give it a new `name`.
2. Change the scene: ball, launch, simulation length, cameras (at least two, unique names),
   rendering, sensor noise and detection settings. Every field is required; unknown or
   duplicate fields are rejected. Each field's unit and frame is documented on the matching
   dataclass in `pfp/config.py`.
3. Run `python -m pfp.run_demo --config configs/<new>.yaml --quick` first, then without
   `--quick`.

The config is checked when loaded (ranges, camera geometry, at least three frames, the
integration step within a frame period) and the toss when simulated (the ball must stay at
least 1 cm above the ground). The ball must stay inside every image in every frame; frames
where it does not are counted in `summary.json` and fail the run. Detection rejects a ball
colour close to grey or to the background colour.

## Decisions and deviations from SPEC.md

Choices made where SPEC.md was ambiguous, contradictory, or not implementable as written.

### Environment and dependencies
- **Python ≥ 3.12** (SPEC says ≥ 3.10). The pinned numpy 2.5 and scipy 1.18 require 3.12;
  older releases have no wheels for the Python 3.14 used for development.
- **`mujoco-core` instead of `mujoco`.** Since MuJoCo 4, `mujoco` is a thin wrapper adding
  glfw, PyOpenGL, websockets and a web viewer, and `import mujoco` then loads glfw.
  `mujoco-core` provides the same `import mujoco` engine with only numpy, so no OpenGL code is
  installed or loaded.
- **`mypy==1.15.0`.** Every later release depends on `pathspec` (MPL-2.0), which the licence
  audit forbids (SPEC §12.2). 1.15.0 runs `--strict` correctly on Python 3.14.
- **Transitive dependencies are pinned too** (`requirements*.txt`), so a clean install
  reproduces the audited environment.

### Simulation
- MuJoCo's **RK4** integrator is used: it is exact for constant acceleration, so ground truth
  equals the analytic parabola to rounding (the default semi-implicit Euler would shift the
  apparent launch velocity by g·dt/2).
- **Frame sampling is exact** (SPEC §6.2 option "step until t_k exactly"): each interval between
  frame times is integrated in equal substeps no longer than `sim.timestep`, so frame times
  need not be multiples of the timestep and no interpolation is involved.
- **Ground clearance:** "lowest point below radius + 0.01 m" is read as the ball centre height
  staying at least radius + 1 cm, i.e. a 1 cm air gap, checked at every substep up to
  `sim.duration`.

### Stage caching (project-owner requirement, beyond SPEC)
- Simulation and rendering are not recomputed when their inputs are unchanged. Each cached
  output stores a SHA-256 **content key** of exactly the inputs that affect it (config values,
  relevant code constants, library versions, a per-stage version number).
- `gt.json` carries its key; `load_or_simulate` reuses it only on an exact match and
  re-simulates on any change, on `--force`, or when the file is unreadable. Ball colour, for
  example, is not part of the simulation key.
- **Frames** (stricter than SPEC §6.4's "skip frames whose PNG already exists"): each
  `frames/<camera>/keys.json` maps a frame file to the key of its whole Mitsuba scene dict
  (camera, film, sampler seed, ball, ground, lights, integrator) plus background colour,
  Mitsuba version and variant, and `RENDER_CACHE_VERSION`. A frame is skipped only if its PNG
  exists and its key matches. Before a PNG is overwritten its old key is removed, and the new
  key is recorded only after the new PNG is in place, so an interrupted run resumes safely.
  Frames numbered beyond the current run, and folders of cameras no longer configured, are
  deleted. `RENDER_CACHE_VERSION` must be bumped when rendering code changes its output; a
  test pins it with a digest of the sRGB encoder.

### Rendering
- **Background by compositing, not by the ambient emitter.** SPEC §6.4 says the constant
  ambient emitter also gives the grey background, but the config sets `render.ambient` and
  `render.background_rgb` separately. Emitters are hidden from camera rays, Mitsuba's
  alpha channel gives geometry coverage, and `background_rgb` is composited behind it in linear
  RGB, so the ambient level only lights the scene.
- Config colours (`color_rgb`, `background_rgb`) are linear RGB; frames are 8-bit sRGB PNGs.
- **Default lighting tuned** (SPEC §6.1 example values changed): `integrator: path`,
  `light_intensity: 40`, `ambient: 0.3`. With the example values (direct, 400, 0.15) the lit
  side saturates (linear red up to 6.8) and `direct` leaves the unlit underside black, which
  shifts the measured centroid by up to 0.6 px. With the tuned values the 95th percentile of
  every ball channel stays below 1 and the 5th percentile of red above 0.1 (linear), and the
  centroid stays within 0.2 px. The path integrator costs about the same (35 ms per 640x480
  frame at 16 spp).

### Sensor model
- Noise is added to the 8-bit sRGB values (SPEC §6.5: sigma "in 8-bit units"), then rounded
  and clipped. Each frame's generator is seeded from (seed, `NOISE_STREAM`, camera, frame),
  apart from the render sampler seeds.
- `degrade_all` writes the degraded frames itself, as SPEC §6.5 asks, although SPEC §12.7 lists
  other modules for I/O. Degraded frames are regenerated on every run: about 25 ms per
  640x480 frame, much less than rendering, so they are not cached. With sigma 0 the PNGs are
  copied byte for byte.

### Detection
- **Membership-weighted centroid** (SPEC §6.6 says "intensity-weighted"). Weighting by
  brightness would pull the centre toward the lit side of the ball. Each pixel is weighted by
  its ball membership instead: its chromaticity, measured from grey, projected onto the ball
  colour's chromaticity. Shading changes all channels alike, so membership tracks how much of
  the pixel the ball covers.
- Known limit: on an edge pixel the brighter of ball and background dominates the colour, so
  strong side lighting still shifts the centre toward the light (0.12 px in a synthetic worst
  case; under 0.16 px on rendered quick-mode frames). Correcting it belongs with the roadmap's
  centre-bias work.
- The colour model assumes a grey scene: a ball colour too close to grey, or a
  `background_rgb` that looks like the ball, is rejected with an error. A ball reaching the
  image border is reported missing rather than measured from its visible part.
- `detect.py` stays free of file I/O: callers pass decoded images.

### Report
- `trajectory.png` shows x–z and y–z side views (GT line, fitted curve, triangulated points)
  and the per-frame 3D error. One colour per role across figures: ground truth blue,
  measurements orange, fitted model aqua.
- Overlays use the degraded frames that detection ran on, at the first, middle and last frame
  (`sample_frames`). Each shows the full frame and a zoom that marks the projected GT centre
  (+) and the detected centre (×), with their distance in the caption.
- `evaluate.py` builds the `summary.json` text and `report.py` writes it, so file I/O stays in
  the report stage (SPEC §12.7).

### Manifest
- The config file is read once (`read_config_source`) and parsed from that text
  (`parse_config_yaml`), so the verbatim text and SHA-256 in `manifest.json` are exactly what
  the run used. The hash covers the file's bytes, matching `sha256sum`.
- The manifest also records `quick`: `--quick` overrides resolution, fps and spp, so the
  config text alone would not reproduce a quick run.
- Library versions cover the direct runtime dependencies plus drjit (Mitsuba's JIT backend).
  The git commit is read only when the package runs from the top of a git checkout
  (`git rev-parse HEAD`, local, no network, inherited `GIT_*` variables ignored); otherwise it
  is `null`. Times are ISO 8601 in UTC.

### Command line (`run_demo`)
- `--out` defaults to `runs/<name>`, and to `runs/<name>-quick` with `--quick`: quick and full
  runs render different frames, so sharing a folder would make each invalidate the other's
  cache. `runs/` is relative to the working directory.
- `--force` recomputes both cached stages (ground truth and frames), not only rendering.
- Output folder: `gt.json`, `frames/`, `degraded/`, `summary.json`, `trajectory.png`,
  `overlays/` (three per camera) and `manifest.json`. The report files of an earlier run are
  deleted when a run starts, so a failed run never leaves a stale `summary.json` behind.
- Exit status: 0 when every SPEC §7.6 check passes, 1 when one fails, 2 when the run cannot
  complete (invalid config, missing file, no usable Mitsuba variant, or too few triangulated
  frames to fit). Errors are printed as one line, without a traceback.

### File I/O helpers
- `pfp/storage.py` holds the shared file helpers (atomic writes, PNG read/write, content keys)
  used by the I/O stages of SPEC §12.7. Writes go to a hidden `.tmp` file that is flushed to
  disk before it is renamed into place, so an interrupted run never leaves a partial output.

### Licence audit
- The audit (`tests/test_licenses.py`) checks each package's *declared* licence: its SPDX
  expression, else its trove classifiers, else its `License` metadata field. Every part must
  belong to a permissive family (MIT, BSD, Apache, ISC, zlib, PSF, CC0/public domain, HPND)
  and none may be copyleft.
- Some permissively licensed wheels bundle native libraries under copyleft licences with
  linking exceptions (e.g. libgfortran in numpy and scipy). These are listed in
  `THIRD_PARTY_LICENSES.md`; they are not audit failures (decision approved by the project
  owner).
- The audit lands in step 1 (not step 9) because `make check`, which includes it, must pass
  from the first merge.
- A package declaring no licence (`UNKNOWN`) passes only when `THIRD_PARTY_LICENSES.md`
  lists it at its exact version with a hand-verified permissive licence; entries for packages
  that are not installed UNKNOWNs fail the audit, so the allowlist cannot go stale.
- The package table in `THIRD_PARTY_LICENSES.md` must match the installed environment (name,
  version, declared licence); the test prints the expected rows when it does not. pip is pinned
  in `requirements-dev.txt` for this reason: the audit lists it, and a venv's bundled pip
  depends on the Python build.

### Tooling
- Pre-commit hooks use `language: unsupported` (pre-commit 4's name for `system`) and take the
  tools from `PATH`: activate `.venv` before committing.
- Whitespace, end-of-file, YAML and large-file checks are local `pygrep`/inline-Python hooks,
  because the usual `pre-commit-hooks` package is not an allowed dependency and the network is
  unavailable.
- Quick test runs (`make test-quick`, the pre-commit hook) pass `--no-cov`: the 80% coverage
  threshold applies to the full suite only.
- Test files beyond those listed in SPEC §4 are added where needed to keep coverage ≥ 80% at
  every merge.
