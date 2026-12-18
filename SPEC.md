# SPEC — Physics from Pixels: minimal functional slice

## 0. Purpose of this document

This spec defines the **first working version** of the repository *Physics from Pixels*. It must be completed in a single Claude Code session. It is a **thin, end-to-end, working closed loop** on the simplest possible case, plus documentation describing the full project and its roadmap.

**Do not implement anything listed in the roadmap (§9).** The roadmap is future work; the docs describe it, the code does not attempt it.

---

## 1. Project summary (context for all decisions)

*Physics from Pixels* identifies the dynamics of a known object in flight and on impact from calibrated multi-camera video, and validates every result against physically simulated, realistically rendered virtual experiments whose true physics is known exactly.

Closed loop: **simulate (MuJoCo) → render (Mitsuba 3) → degrade (sensor model) → measure (detect + triangulate) → identify (fit physical model) → validate (score against ground truth)**.

Methods are classical only: known object, calibrated cameras, first-principles models, least-squares estimation. **No machine learning of any kind.**

---

## 2. What this slice does

One experiment: **a ball tossed in free flight** (no drag, no spin, no bounce), observed by **two fixed calibrated cameras**.

1. **Simulate** the toss in MuJoCo; record ground-truth (GT) ball positions at the camera frame times.
2. **Render** each frame from both cameras with Mitsuba 3.
3. **Degrade** frames with a minimal sensor model (seeded Gaussian noise; default small).
4. **Detect** the ball in each image (colour threshold + sub-pixel centroid).
5. **Triangulate** 3D positions from the two views (linear DLT).
6. **Identify** gravity: fit a constant-acceleration model by linear least squares; recover the acceleration vector → **g**.
7. **Validate**: compare against GT; write a summary JSON and a figure.

`python -m pfp.run_demo --config configs/toss_basic.yaml` runs the whole loop on CPU in a few minutes.

---

## 3. Hard constraints

- **Python ≥ 3.10.** Python only in this slice (no C++ yet; the C++ core is a roadmap milestone).
- **CPU only.** No GPU, no CUDA, **no OpenGL**: never call MuJoCo's renderer or viewer.
- **No network at runtime.** Everything installs from pip; nothing is downloaded by the code.
- **Runtime dependencies (pip only, exact pins in `requirements.txt`):** `mujoco`, `mitsuba`, `numpy`, `scipy`, `pyyaml`, `matplotlib`.
- **Development dependencies (exact pins in `requirements-dev.txt`):** `pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`, `pip-licenses`. See §12.
- Do not add others without strong need. **Do not use OpenCV** in this slice.
- **Licences: permissive only** (MIT, BSD, Apache-2.0, ISC, zlib, PSF, public domain). **No copyleft at all**: no GPL, LGPL, AGPL, MPL, EPL — including transitive dependencies.
- **No ML:** no PyTorch, TensorFlow, ONNX, scikit-learn, or any learned model.
- Deterministic: all randomness seeded from the config.

---

## 4. Repository layout

```
physics-from-pixels/
├── README.md
├── LICENSE                      # MIT
├── CLAUDE.md
├── SPEC.md                      # this file
├── THIRD_PARTY_LICENSES.md
├── pyproject.toml               # project metadata + ruff, mypy, pytest, coverage config
├── Makefile                     # install, format, lint, typecheck, test, check, demo
├── .pre-commit-config.yaml      # local hooks only (no network)
├── requirements.txt             # runtime, exact pins
├── requirements-dev.txt         # dev tools, exact pins
├── .gitignore                   # ignores runs/, __pycache__, .pytest_cache, .mypy_cache, .ruff_cache, .coverage
├── configs/
│   └── toss_basic.yaml
├── docs/
│   ├── ROADMAP.md
│   ├── ARCHITECTURE.md
│   └── SCOPE.md
├── pfp/
│   ├── __init__.py
│   ├── config.py        # load + validate YAML into dataclasses
│   ├── cameras.py       # pinhole model, intrinsics/extrinsics, projection, Mitsuba sensor construction
│   ├── sim.py           # MuJoCo model + simulation, GT export
│   ├── render.py        # Mitsuba scene, per-frame resumable rendering
│   ├── sensor.py        # noise model
│   ├── detect.py        # colour threshold + connected component + sub-pixel centroid
│   ├── triangulate.py   # linear DLT (+ optional reprojection refinement)
│   ├── identify.py      # constant-acceleration least-squares fit
│   ├── evaluate.py      # metrics vs GT
│   ├── report.py        # figure + summary JSON
│   ├── manifest.py      # run manifest (config hash, seed, library versions, variant)
│   └── run_demo.py      # CLI entry point, runs the full loop
├── tests/
│   ├── test_cameras.py
│   ├── test_triangulate.py
│   ├── test_identify.py
│   ├── test_detect.py
│   ├── test_end_to_end.py
│   └── test_licenses.py
└── examples/
    └── toss_basic/      # small committed sample output (see §8)
```

Run outputs go to `runs/<config_name>/` (git-ignored).

---

## 5. Conventions (critical — most bugs will come from here)

### 5.1 World frame
- Right-handed, **z up**, metres, seconds. Gravity = (0, 0, −9.81) m/s² (MuJoCo default).

### 5.2 Camera model (our convention = OpenCV convention)
- Camera frame: **x right, y down, z forward** (optical axis).
- Intrinsics `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, square pixels (`fx = fy`), no distortion in this slice.
- **Pixel coordinates are continuous with pixel centres at integer coordinates** (pixel (0,0) centre is at (0.0, 0.0); image spans [−0.5, W−0.5]).
- Extrinsics: `x_cam = R · x_world + t`; projection `P = K [R | t]`.
- Cameras are defined in the config by: position, look-at target, world up vector, horizontal FOV (degrees), resolution (W, H). Derive `K`, `R`, `t` from these in `cameras.py`.

### 5.3 Mitsuba ↔ our model
- Build the Mitsuba `perspective` sensor from the **same** config values (`fov`, `fov_axis='x'`, `look_at` transform, film W×H).
- **Do not assume Mitsuba's internal camera axes or film orientation.** Mitsuba's camera-local frame and film y-direction may differ from ours. Determine the mapping empirically and lock it with the test in §7.1.
- Mitsuba's normalised film coordinates have pixel *i* centre at `(i + 0.5) / W`. Convert explicitly: `u_ours = x_norm · W − 0.5`, `v_ours = y_norm · H − 0.5` (after any required axis flip, as established by the test).

### 5.4 Time
- Camera frame rate from config (default 60 fps). Frame *k* is at `t_k = k / fps`, global shutter, no motion blur in this slice. Both cameras are synchronised.

---

## 6. Module specifications

### 6.1 `config.py`
Load YAML into typed dataclasses; validate required fields, units, and value ranges; fail with clear messages. Example config (`configs/toss_basic.yaml`):

```yaml
name: toss_basic
seed: 42
ball:
  radius: 0.05          # m
  mass: 0.2             # kg
  color_rgb: [0.95, 0.45, 0.05]   # orange, linear RGB reflectance
launch:
  position: [0.0, 0.0, 1.0]       # m
  velocity: [2.0, 0.3, 4.0]       # m/s
sim:
  timestep: 0.0005                # s
  duration: 0.85                  # s, must end before ball reaches the ground
cameras:
  fps: 60
  resolution: [640, 480]
  list:
    - name: cam_a
      position: [1.0, -5.0, 1.6]
      look_at: [1.0, 0.0, 1.5]
      up: [0, 0, 1]
      fov_deg: 50
    - name: cam_b
      position: [6.0, 0.3, 1.6]
      look_at: [1.0, 0.0, 1.5]
      up: [0, 0, 1]
      fov_deg: 50
render:
  variants: [llvm_ad_rgb, scalar_rgb]   # first available is used
  integrator: direct
  spp: 16
  light_position: [2.0, -2.0, 6.0]
  light_intensity: 400.0
  ambient: 0.15
  background_rgb: [0.5, 0.5, 0.5]
sensor:
  noise_sigma: 1.0      # in 8-bit units; 0 disables
detect:
  min_area_px: 6
```

(Tune values so the ball stays fully inside both images for all frames and never touches the ground; a test enforces this — §7.5.)

### 6.2 `sim.py`
- Build an MJCF string: a ground plane (for the scene, not used for contact in this slice) and a sphere body with a `freejoint`, given radius and mass. No damping, no fluid forces (air density 0).
- Set initial position and linear velocity from config. Step with the configured timestep; sample GT ball centre positions at each camera frame time `t_k` (step until `t_k` exactly, or interpolate linearly between steps — document which).
- Export `gt.json`: frame times, positions, launch state, gravity vector, timestep.
- Stop before the ball's lowest point is below `radius + 0.01` m; raise an error if the configured duration violates this.

### 6.3 `cameras.py`
- `Camera` dataclass with `K`, `R`, `t`, `W`, `H`, `name`.
- `from_config(...)`, `project(points_world) -> (N,2)`, `ray_directions(pixels) -> (N,3)` in world frame, `P` matrix.
- `to_mitsuba_sensor_dict(...)` builds the Mitsuba sensor dict from the same parameters.

### 6.4 `render.py`
- Select the first available Mitsuba variant from the config list; record it in the manifest.
- Per frame and per camera, build the scene with `mi.load_dict` (rebuilding per frame is acceptable for this tiny scene): sphere at GT position with diffuse BSDF (ball colour), large diffuse grey ground rectangle, point light, constant ambient emitter (also gives the grey background), integrator from config, `independent` sampler with seed derived from (global seed, camera index, frame index).
- Write 8-bit sRGB PNG frames to `runs/<name>/frames/<cam>/<frame:05d>.png`.
- **Resumable:** skip frames whose PNG already exists; write each frame atomically (temp file + rename).

### 6.5 `sensor.py`
- Apply seeded Gaussian noise (σ from config, in 8-bit units) and clip; write degraded frames to `runs/<name>/degraded/<cam>/`. σ = 0 copies frames unchanged.

### 6.6 `detect.py`
- Colour threshold tuned to the ball colour vs grey background (e.g. on chromaticity or an R−B margin), robust to the configured noise.
- `scipy.ndimage.label` → keep the largest component above `min_area_px`.
- Sub-pixel centroid = intensity-weighted mean of the component's pixel coordinates (our pixel convention §5.2).
- Return per-frame detections (or a missing flag).

### 6.7 `triangulate.py`
- Linear DLT from the two projection matrices (normalised/well-conditioned).
- Optional refinement: minimise total reprojection error with `scipy.optimize.least_squares`.
- Return 3D points and per-view reprojection errors.

### 6.8 `identify.py`
- Fit `p(t) = p0 + v0·t + ½·a·t²` to the triangulated points by **linear least squares** (all three axes jointly or per axis).
- Return `p0`, `v0`, `a`, `g_est = |a|`, angle between `a` and −z, residual RMS.

### 6.9 `evaluate.py`
Metrics written to `summary.json`:
- 3D position error vs GT: RMS and max (mm).
- Reprojection error of detections: RMS (px), per camera.
- Detection error: detected centroid vs projected GT centre, RMS and max (px), per camera. (A small bias is expected: the image of a sphere is an ellipse whose centroid is not the projected centre. Report it; correcting it is a roadmap item.)
- `g_est`, relative error vs 9.81 (%), angle of `a` vs −z (deg).
- `p0`, `v0` errors vs launch state.
- Detection rate per camera.

### 6.10 `report.py`
- One matplotlib figure `trajectory.png`: GT vs estimated trajectory (x–z and y–z views, or 3D), plus per-frame 3D error.
- One overlay image per camera for 3 sample frames: frame with GT projection and detection marked.

### 6.11 `manifest.py`
`manifest.json`: config (verbatim) and its SHA-256, seed, Mitsuba variant used, Python and library versions, timestamps, git commit hash if available.

### 6.12 `run_demo.py`
CLI: `--config`, `--out` (default `runs/<name>`), `--force` (re-render), `--quick` (overrides resolution to 320×240, fps to 30, spp to 4 for fast checks). Prints a short summary table at the end. Exit code non-zero if acceptance thresholds (§7.6) fail.

---

## 7. Tests and acceptance criteria (pytest)

### 7.1 `test_cameras.py` — camera consistency (**first and most important**)
- For a grid of pixel positions, Mitsuba's generated ray directions (via the sensor's `sample_ray`) must match `Camera.ray_directions` from our model within **1e-5 rad**. This locks the axis/flip/pixel-centre conventions of §5.3.
- `project` of points along a ray returns the originating pixel within 1e-6 px.

### 7.2 `test_triangulate.py`
- Exact synthetic projections (no rendering) of random 3D points triangulate back within 1e-6 m.

### 7.3 `test_identify.py`
- Exact synthetic parabola samples recover `a` within 1e-9 relative; with added Gaussian noise, error scales as expected.

### 7.4 `test_detect.py`
- On a rendered single frame (low resolution, small spp), detected centroid lies within **0.5 px** of the projected GT centre.

### 7.5 `test_end_to_end.py`
- Runs the full loop in `--quick` mode in a temp dir (target < 2 min on 4 CPU cores).
- Asserts: ball fully inside both images in all frames; detection rate 100%; `g` relative error < 2%.

### 7.6 Acceptance thresholds for the default config (`run_demo` full run)
- Camera consistency test passes (§7.1).
- Detection rate 100% in both cameras.
- 3D RMS error < 5 mm.
- **`g` relative error < 2%** (target < 1%).
- Angle between `a` and −z < 1°.

### 7.7 `test_licenses.py`
- Run `pip-licenses` (format JSON) on the installed environment (runtime **and** dev dependencies); **fail** if any package licence contains GPL, LGPL, AGPL, MPL, EPL, or "Mozilla"/"Eclipse". Packages reporting UNKNOWN must be listed with their verified licence in `THIRD_PARTY_LICENSES.md`; the test reads an allowlist from that file and fails on unexplained UNKNOWNs.

---

## 8. Committed example output

After the full run passes, copy a **small** subset into `examples/toss_basic/` and commit it:
- `summary.json`, `manifest.json`, `gt.json`, `trajectory.png`
- 3 overlay images per camera
- 3 raw frames per camera
Total under ~5 MB. Bulk `runs/` stays git-ignored.

---

## 9. Documentation to write

Write clearly, concisely, in English. **Wording rules:** describe rendered output as *virtual experiments* with exact ground truth used to test this project's own classical estimation algorithms. **Never** use the words *dataset*, *synthetic data generation*, *training*, *learning*, *AI*, *benchmark* (for models), *detector* in the ML sense.

### 9.1 `README.md`
1. One-paragraph pitch: identify the dynamics of known objects in flight and on impact from calibrated multi-camera video; validate against physically simulated, realistically rendered virtual experiments whose true physics is known.
2. **Why**: real experiments never reveal the true coefficients; virtual experiments make every error measurable and attributable (method vs blur vs noise vs camera layout).
3. The closed loop (simulate → render → degrade → measure → identify → predict → validate), with a short diagram.
4. **Current state**: what this slice does (free-flight toss, 2 cameras, recovers g) and its measured results (link `examples/toss_basic/`).
5. **Hard problems ahead** (summary of the roadmap): identification through brief, blurred impacts at limited frame rates; spin from motion-blurred texture; sub-pixel geometric consistency across simulator, renderer and measurement; automatic phase segmentation and model selection; predictability horizon of chaotic outcomes.
6. Quick start (install, run demo, run tests), requirements (CPU only, no GPU).
7. Licence (MIT) and pointer to `THIRD_PARTY_LICENSES.md` and `docs/SCOPE.md`.

### 9.2 `docs/ROADMAP.md`
Milestones, each with goal and measurable bar. Mark M0 as done.

| # | Milestone | Bar |
|---|---|---|
| M0 | Free-flight toss, 2 cameras, recover g (this slice) | g within 2% |
| M1 | Aerodynamic drag applied via own force callback; identify C_d by nonlinear least squares (own Levenberg–Marquardt) | C_d within 3% |
| M2 | Bounce on ground: phase split by residuals; identify restitution (GT computed from GT velocities); predict next bounce | e within 3%; bounce point within 1 cm |
| M3 | C++17 measurement core (detection, triangulation, tracking, solver) with pybind11; Kalman tracking with gating; candidate verification by epipolar and physical consistency; distractors in scenes (shadows, clutter, highlights) | parity with Python results; zero false tracks on distractor scenes |
| M4 | Motion blur via sub-frame integration; streak (capsule) fitting; ellipse-centre bias correction | g and C_d bars hold at 50 fps with blur |
| M5 | Spin: textured ball; spin from texture rotation and blur; Magnus lift identification | spin within 3%; C_L within 5% |
| M6 | Uncertainty: covariance of all estimates; error budget sweeps (noise, blur, fps, camera count/placement, staggered shutters) | predicted vs measured error within 20% |
| M7 | Non-spherical rigid bodies: model-based 6-DoF tracking (silhouette/edge alignment); block on incline (friction); tumbling block (inertia ratios) | pose within 1 mm / 0.5°; μ within 3% |
| M8 | Automatic phase segmentation (flight/impact/slide/roll/rest) and model selection (nested models, BIC; IMM online) | phase boundaries within 1 frame; correct model ≥ 99% |
| M9 | Capstone: dice throw — predict final face; predictability horizon via GT perturbation ensembles | report horizon; ≥ 95% correct beyond horizon threshold |

Also state the two validity rules: (1) avoid the *inverse crime* — generate with a higher-fidelity simulation than the identification model; (2) ground-truth parameters are defined so they match what was simulated (restitution from GT velocities, aerodynamic forces applied by our own callbacks, friction = MuJoCo μ).

### 9.3 `docs/ARCHITECTURE.md`
Module overview, data flow and file formats (`gt.json`, frames, `summary.json`, `manifest.json`), the conventions of §5, how resumable rendering works, and how to add a new experiment config.

### 9.4 `docs/SCOPE.md`
- Classical estimation only: no trained models, no ML libraries.
- Virtual experiments serve as ground truth for this project's own algorithms only.
- No real or personal data; no network access; CPU only.
- Permissive dependencies only; licence audit enforced by tests.

### 9.5 `THIRD_PARTY_LICENSES.md`
Table: package, exact version, licence, source URL — for every installed package (direct and transitive), generated from `pip-licenses` and checked by hand for UNKNOWN entries.

---

## 10. Implementation order

Each step below is done on its own feature branch and merged into `main` following §12.4.

1. Repo skeleton, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `Makefile`, `.pre-commit-config.yaml`, `.gitignore`, LICENSE, `config.py`. `make check` must pass from this first merge onwards.
2. `cameras.py` + **test 7.1 passing** (do not proceed until it passes).
3. `sim.py` (+ GT export).
4. `render.py` (+ resumable), `sensor.py`.
5. `detect.py` + test 7.4.
6. `triangulate.py`, `identify.py` + tests 7.2, 7.3.
7. `evaluate.py`, `report.py`, `manifest.py`, `run_demo.py`.
8. Tune config so §7.6 thresholds pass; end-to-end test 7.5.
9. Licence test 7.7 + `THIRD_PARTY_LICENSES.md`.
10. Docs (§9), committed example (§8).

## 11. Definition of done
- `pip install -r requirements.txt -r requirements-dev.txt` works in a clean venv.
- `make check` passes on `main` (format check, lint, type check, tests with coverage threshold, licence audit).
- `python -m pfp.run_demo --config configs/toss_basic.yaml` passes all §7.6 thresholds and prints the summary.
- Git history on `main` shows one `--no-ff` merge commit per implementation step (§10), and `main` passed `make check` at every merge.
- `main` is tagged `v0.1.0`.
- Docs complete per §9; example committed per §8; no roadmap items implemented.

---

## 12. Engineering practices

### 12.1 Formatting and linting — `ruff`
- `ruff format` is the only formatter. Line length 100.
- `ruff check` with at least these rule sets enabled in `pyproject.toml`: `E`, `W`, `F` (pycodestyle/pyflakes), `I` (import sorting), `B` (bugbear), `UP` (pyupgrade), `N` (naming), `SIM` (simplify), `NPY` (NumPy), `RUF`, `D` (docstrings, numpy convention; tests exempt).
- No blanket `# noqa`; any suppression is targeted (`# noqa: <code>`) with a short justification comment.

### 12.2 Static type checking — `mypy`
- Type hints on all functions in `pfp/` (parameters and return values).
- `mypy --strict` on `pfp/` (tests may be less strict). Third-party packages without type stubs (`mujoco`, `mitsuba`) are configured with `ignore_missing_imports` **per module**, not globally.
- If `mypy` or any of its transitive dependencies fails the licence audit (§7.7), pin a compliant version; if none exists, remove `mypy`, record the reason in `docs/ARCHITECTURE.md`, and keep full type hints anyway.

### 12.3 Testing
- `pytest` with `pytest-cov`; coverage measured on `pfp/`, **minimum 80% line coverage**, enforced by `--cov-fail-under=80` in `pyproject.toml`. `run_demo.py` CLI glue may be excluded from coverage.
- Unit tests are fast and deterministic (no rendering) except where a test explicitly needs a render (§7.1, §7.4, §7.5); mark those with `@pytest.mark.render`.
- Two entry points: `make test-quick` (excludes `render` marker, runs in seconds) and `make test` (everything).
- Every bug fixed gets a regression test.

### 12.4 Git workflow
- `main` is **always in a working state**: `make check` passes on every commit reachable from `main`'s first-parent history.
- All work happens on **feature branches** created from up-to-date `main`, named `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, `test/<topic>`, `chore/<topic>`.
- Commits are small and focused, with **Conventional Commits** messages (`feat: ...`, `fix: ...`, `docs: ...`, `test: ...`, `refactor: ...`, `chore: ...`), imperative mood, subject ≤ 72 characters, body explaining *why* when not obvious.
- Before merging: rebase or merge `main` into the branch if needed, run `make check` on the branch, then merge with **`git merge --no-ff <branch>`** into `main` with a merge message summarising the step. Delete the branch after merging.
- Never commit directly to `main` (except the very first initial commit creating the empty repository), never force-push `main`, never rewrite `main`'s history.
- Never commit generated outputs (`runs/`), caches, or large binaries. Only the small curated `examples/` output is committed.
- Tag the final state `v0.1.0` (annotated tag).

### 12.5 Pre-commit hooks (offline)
- `.pre-commit-config.yaml` uses **`repo: local`** hooks only (the environment has no network), calling the pip-installed tools: `ruff format --check`, `ruff check`, `mypy pfp`, `pytest -m "not render" -q`.
- Also local checks for: trailing whitespace, end-of-file newline, YAML validity, files larger than 1 MB (block unless under `examples/`).
- `make install` runs `pre-commit install`.

### 12.6 Makefile targets
| Target | Does |
|---|---|
| `make install` | install runtime + dev requirements, `pre-commit install` |
| `make format` | `ruff format .` and `ruff check --fix .` |
| `make lint` | `ruff format --check .` and `ruff check .` |
| `make typecheck` | `mypy pfp` |
| `make test-quick` | `pytest -m "not render"` |
| `make test` | full `pytest` with coverage |
| `make licenses` | licence audit test only |
| `make check` | `lint` + `typecheck` + `test` + `licenses` — the merge gate |
| `make demo` | full `run_demo` on the default config |
| `make demo-quick` | `run_demo --quick` |

### 12.7 Code quality rules
- Public functions and classes have numpy-style docstrings stating units and coordinate frames where relevant.
- No `print` in library code (`pfp/`), use `logging`; only `run_demo.py` prints the final summary.
- No magic numbers for physical or camera quantities: they come from the config or named constants.
- Pure functions where practical; I/O isolated in `render.py`, `report.py`, `manifest.py` and the CLI.
