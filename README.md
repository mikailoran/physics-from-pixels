# Physics from Pixels

Physics from Pixels identifies the dynamics of known objects in flight and on impact from
calibrated multi-camera video, using classical geometry, least squares and filtering. Every
method is validated against virtual experiments: physically simulated, realistically rendered
scenes whose true physics is known exactly.

## Why

A real experiment never reveals its true coefficients: a measured drag coefficient or
restitution can only be compared with another measurement. In a virtual experiment the ground
truth is exact, so every error is measurable, and it can be attributed to its cause (the
method, motion blur, sensor noise or the camera layout) by changing one factor at a time.

## The closed loop

```
 simulate ──► render ──► degrade ──► measure ──► identify ──► predict ──► validate
 (MuJoCo)    (Mitsuba)   (sensor     (detect,     (fit the     (future      (compare with
                          model)     triangulate)  model)       motion)      ground truth)
     ▲                                                                            │
     └──────────────────────── exact ground truth ────────────────────────────────┘
```

## Current state

This first slice closes the loop on the simplest case: a ball tossed in free flight, seen by
two synchronised cameras, from which the method recovers gravity. A full run of
`configs/toss_basic.yaml` (640×480, 60 fps, 52 frames) gives:

| Measure | Result | Acceptance limit |
|---|---|---|
| Our camera model vs Mitsuba's rays | 5.7e-8 rad | < 1e-5 rad |
| Detection rate | 100% in both cameras | 100% |
| 3D position error | 0.65 mm RMS | < 5 mm |
| g relative error | 0.018% (9.8118 vs 9.81 m/s²) | < 2% |
| Angle of fitted acceleration to −z | 0.011° | < 1° |

The run's summary, manifest, figures, overlays and sample frames are in
[`examples/toss_basic/`](examples/toss_basic/). Prediction is not part of this slice; it
starts with bounces (milestone M2).

## Hard problems ahead

The [roadmap](docs/ROADMAP.md) leads from this toss to a dice throw. The hard parts are:

- identifying the physics of brief, blurred impacts at limited frame rates;
- measuring spin from motion-blurred texture;
- keeping simulator, renderer and measurement geometrically consistent to a fraction of a
  pixel;
- segmenting motion into phases (flight, impact, slide, roll, rest) and selecting a model for
  each automatically;
- finding the horizon beyond which a chaotic outcome stops being predictable.

## Quick start

Requirements: Python 3.12 or later, CPU only (no GPU, no OpenGL), no network access at run
time. `make install` creates `.venv` with `python3`; if that is older than 3.12, create
`.venv` yourself first (for example `python3.12 -m venv .venv`) and `make install` keeps it. Developed and tested on Linux x86-64 with Python 3.14. Mitsuba's `llvm_ad_rgb` variant
needs the LLVM shared library; without it the run falls back to the slower `scalar_rgb`.

```
make install      # .venv with the pinned runtime and development packages, pre-commit hooks
make demo-quick   # whole loop at 320x240, 30 fps, 4 spp: a few seconds
make demo         # whole loop on configs/toss_basic.yaml; exits non-zero if a check fails
make check        # format check, lint, type check, tests with coverage, licence audit
```

`make demo` runs `python -m pfp.run_demo --config configs/toss_basic.yaml`; outputs go to
`runs/toss_basic/`, and an unchanged simulation or frame is never computed twice. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the modules, file formats and how to add an
experiment.

## Licence

MIT, see [`LICENSE`](LICENSE). Every dependency is permissively licensed; see
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and the project's scope in
[`docs/SCOPE.md`](docs/SCOPE.md).
