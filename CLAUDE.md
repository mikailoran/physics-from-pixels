# CLAUDE.md — rules for working in this repository

Read `SPEC.md` first. It is the source of truth for scope, conventions and acceptance criteria.

## Scope discipline
- Implement **only** what SPEC.md describes. Items in `docs/ROADMAP.md` (beyond M0) are future work: do not implement them, even partially.
- If something in the spec is ambiguous, choose the simplest option, note it in `docs/ARCHITECTURE.md`, and continue.

## Environment constraints (must hold at all times)
- CPU only. No GPU, no CUDA, **no OpenGL**: never use MuJoCo's renderer or viewer.
- No network access at runtime; the code must never download anything.
- Dependencies come from pip only, with exact version pins in `requirements.txt`.
- Do not add dependencies beyond those listed in SPEC.md §3 without a strong reason, documented in `docs/ARCHITECTURE.md`.

## Licences
- Permissive licences only (MIT, BSD, Apache-2.0, ISC, zlib, PSF, public domain).
- **No copyleft whatsoever**, including transitive dependencies: no GPL, LGPL, AGPL, MPL, EPL.
- Keep `THIRD_PARTY_LICENSES.md` and `tests/test_licenses.py` passing after any dependency change.

## No machine learning
- No PyTorch, TensorFlow, ONNX, scikit-learn, or any learned or pretrained model.
- All estimation is classical: geometry, least squares, filtering.

## Conventions
- World: right-handed, z up, metres, seconds.
- Camera: OpenCV convention (x right, y down, z forward); pixel centres at integer coordinates.
- Never assume Mitsuba's internal camera axes; the camera consistency test (SPEC §7.1) is authoritative.

## Working rules
- Run `make check` (format check, lint, type check, tests with coverage, licence audit) before claiming any step is done; report failures honestly.
- Keep generated outputs in `runs/` (git-ignored). Only the small example in `examples/` is committed.
- All randomness seeded from the config; results must be reproducible.
- Follow SPEC.md §12 for formatting (`ruff format`), linting (`ruff check`), typing (`mypy --strict` on `pfp/`), testing (`pytest`, ≥ 80% coverage) and code quality rules.

## Git workflow (SPEC.md §12.4)
- `main` must always be in a working state: `make check` passes at every merge.
- Work only on feature branches (`feat/`, `fix/`, `docs/`, `test/`, `chore/`) created from up-to-date `main`; one branch per implementation step.
- Small commits with Conventional Commits messages.
- Merge into `main` only with `git merge --no-ff <branch>`, after `make check` passes on the branch; delete the branch afterwards.
- Never commit directly to `main`, never force-push or rewrite `main`'s history.
- Pre-commit hooks are local only (no network); do not bypass them with `--no-verify`.

## Wording in docs and code comments
- Rendered output = "virtual experiments" with exact ground truth, used to test this project's own classical algorithms.
- Never use: "dataset", "synthetic data generation", "training", "learning", "AI".
