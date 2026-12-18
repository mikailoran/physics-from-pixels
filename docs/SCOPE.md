# Scope

- **Classical estimation only.** Measurement and identification use geometry, least squares
  and filtering. No trained models and no ML libraries (such as PyTorch, TensorFlow or ONNX)
  are used or planned.
- **Virtual experiments as ground truth for this project only.** Rendered scenes exist to test
  this project's own algorithms against exact ground truth. They are not produced for any
  other purpose.
- **No real or personal data.** Every image is rendered from a config in this repository.
  The code never accesses the network, and it runs on the CPU alone (no GPU, no OpenGL).
- **Permissive dependencies only.** Every installed package must declare a permissive licence
  (MIT, BSD, Apache-2.0, ISC, zlib, PSF, public domain); copyleft is excluded, transitive
  dependencies included. `tests/test_licenses.py` enforces this as part of `make check`, and
  `THIRD_PARTY_LICENSES.md` lists every package and the native components bundled in wheels.
