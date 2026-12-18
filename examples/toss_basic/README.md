# Example run: `toss_basic`

A small part of the output of

```
python -m pfp.run_demo --config configs/toss_basic.yaml
```

on the commit recorded in `manifest.json` (full resolution: 640×480, 60 fps, 16 spp, two
cameras, 52 frames). The full output goes to `runs/toss_basic/`, which is not committed.

## Results

| Measure | Value | Acceptance limit (SPEC §7.6) |
|---|---|---|
| Camera rays, our model vs Mitsuba | 5.7e-8 rad | < 1e-5 rad |
| Detection rate | 100% in both cameras | 100% |
| Detection error vs projected ground truth | 0.08 px RMS, 0.14 px max | |
| 3D position error | 0.65 mm RMS, 0.89 mm max | < 5 mm RMS |
| Estimated g | 9.8118 m/s² (true 9.81) | |
| g relative error | 0.018% | < 2% (target < 1%) |
| Angle of fitted acceleration to −z | 0.011° | < 1° |
| Launch position / velocity error | 0.48 mm / 1.06 mm/s | |

## Files

| Path | Content |
|---|---|
| `summary.json` | Every metric and acceptance check of the run |
| `manifest.json` | Config text and SHA-256, seed, Mitsuba variant, library versions, times, git commit |
| `gt.json` | Ground-truth ball positions at every frame time |
| `trajectory.png` | Side views of ground truth, triangulated points and fitted model; per-frame 3D error |
| `overlays/` | First, middle and last frame of each camera with the projected ground-truth centre (+) and detected centre (×) |
| `frames/<camera>/` | The same three rendered frames per camera, before sensor noise |

File formats are described in `docs/ARCHITECTURE.md`.
