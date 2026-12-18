# Roadmap

Each milestone has a goal and a measurable bar, checked against the exact ground truth of
virtual experiments. Only M0 is implemented.

| # | Milestone | Bar | Status |
|---|---|---|---|
| M0 | Free-flight toss, 2 cameras, recover g (this slice) | g within 2% | **Done**: 0.018% on `toss_basic` |
| M1 | Aerodynamic drag applied via own force callback; identify C_d by nonlinear least squares (own Levenberg–Marquardt) | C_d within 3% | |
| M2 | Bounce on ground: phase split by residuals; identify restitution (GT computed from GT velocities); predict next bounce | e within 3%; bounce point within 1 cm | |
| M3 | C++17 measurement core (detection, triangulation, tracking, solver) with pybind11; Kalman tracking with gating; candidate verification by epipolar and physical consistency; distractors in scenes (shadows, clutter, highlights) | parity with Python results; zero false tracks on distractor scenes | |
| M4 | Motion blur via sub-frame integration; streak (capsule) fitting; ellipse-centre bias correction | g and C_d bars hold at 50 fps with blur | |
| M5 | Spin: textured ball; spin from texture rotation and blur; Magnus lift identification | spin within 3%; C_L within 5% | |
| M6 | Uncertainty: covariance of all estimates; error budget sweeps (noise, blur, fps, camera count/placement, staggered shutters) | predicted vs measured error within 20% | |
| M7 | Non-spherical rigid bodies: model-based 6-DoF tracking (silhouette/edge alignment); block on incline (friction); tumbling block (inertia ratios) | pose within 1 mm / 0.5°; μ within 3% | |
| M8 | Automatic phase segmentation (flight/impact/slide/roll/rest) and model selection (nested models, BIC; IMM online) | phase boundaries within 1 frame; correct model ≥ 99% | |
| M9 | Capstone: dice throw — predict final face; predictability horizon via GT perturbation ensembles | report horizon; ≥ 95% correct beyond horizon threshold | |

## Validity rules

Every milestone's results count only if both rules hold:

1. **Avoid the inverse crime.** Virtual experiments are generated with a higher-fidelity
   simulation than the model being identified, so the identification never just inverts its
   own generator. In M0 the free flight is exactly the constant-acceleration model, so the
   added fidelity lies in the image chain the estimator must invert (rendering, noise,
   detection); from M1 on it also lies in the dynamics.
2. **Ground truth means what was simulated.** Ground-truth parameters are defined to match the
   simulation exactly: restitution is computed from ground-truth velocities, aerodynamic forces
   are applied by the project's own callbacks, and friction is MuJoCo's μ.
