# CLAUDE.md — rules for working in this repository

Read these first; together they are the source of truth:
- `docs/SCOPE.md`: what the project does and does not do.
- `docs/ARCHITECTURE.md`: modules, conventions, file formats and design decisions.
- `docs/ROADMAP.md`: milestones and their acceptance bars. M0 is done.

## Scope discipline
- Implement **only** what the current request asks for. Items in `docs/ROADMAP.md` (beyond M0) are future work: do not implement them, even partially, unless the request is for that milestone.
- If a requirement is ambiguous, choose the simplest option, note it in `docs/ARCHITECTURE.md`, and continue.

## Environment constraints (must hold at all times)
- CPU only. No GPU, no CUDA, **no OpenGL**: never use MuJoCo's renderer or viewer.
- No network access at runtime; the code must never download anything.
- Dependencies come from pip only, with exact version pins in `requirements.txt`.
- Do not add dependencies beyond those in `requirements.txt` and `requirements-dev.txt` without a strong reason, documented in `docs/ARCHITECTURE.md`.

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
- Never assume Mitsuba's internal camera axes; the camera consistency test (`tests/test_cameras.py`) is authoritative.

## Working rules
- Run `make check` (format check, lint, type check, tests with coverage, licence audit) before claiming any step is done; report failures honestly.
- Keep generated outputs in `runs/` (git-ignored). Only the small example in `examples/` is committed.
- All randomness seeded from the config; results must be reproducible.
- Formatting (`ruff format`), linting (`ruff check`), typing (`mypy --strict` on `pfp/`) and testing (`pytest`, ≥ 80% coverage) are configured in `pyproject.toml`.

## Code quality
- Public functions and classes have numpy-style docstrings stating units and coordinate frames where relevant.
- No `print` in `pfp/`, use `logging`; only `run_demo.py` prints.
- No magic numbers for physical or camera quantities: they come from the config or named constants.
- Pure functions where practical; file I/O only in the modules marked in `docs/ARCHITECTURE.md`.
- Suppress a lint rule only with a targeted `# noqa: <code>` and a short justification.
- Mark tests that need Mitsuba with `@pytest.mark.render`. Every bug fixed gets a regression test.

## Git workflow
- `main` must always be in a working state: `make check` passes at every merge.
- Work only on feature branches (`feat/`, `fix/`, `docs/`, `test/`, `chore/`) created from up-to-date `main`; one branch per implementation step.
- Small commits with Conventional Commits messages: imperative mood, subject ≤ 72 characters.
- Merge into `main` only with `git merge --no-ff <branch>`, after `make check` passes on the branch; delete the branch afterwards.
- Never commit directly to `main`, never force-push or rewrite `main`'s history.
- Pre-commit hooks are local only (no network); do not bypass them with `--no-verify`.

## Wording in docs and code comments
- Rendered output = "virtual experiments" with exact ground truth, used to test this project's own classical algorithms.
- Never use: "dataset", "synthetic data generation", "training", "learning", "AI".
