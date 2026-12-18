# Architecture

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
