# Third-party licences

Physics from Pixels is released under the MIT licence (`LICENSE`). It depends only on
permissively licensed packages (MIT, BSD, Apache-2.0, ISC, zlib, PSF, public domain); no
copyleft licence (GPL, LGPL, AGPL, MPL, EPL) is accepted, transitive dependencies included.

`tests/test_licenses.py` enforces this on the installed environment (runtime and development
packages). For each package it takes the *declared* licence: the SPDX licence expression if
there is one, else the trove classifiers, else the free-text `License` field, as reported by
`pip-licenses`. It also checks that the tables below match the installed environment.

## Installed packages

Generated from `pip-licenses` (`--with-system --with-urls`), with the licence the audit
reads. The table must match the installed environment, so `make check` expects a venv holding
exactly `requirements.txt` and `requirements-dev.txt` (as `make install` creates it). After any
dependency change, `make licenses` fails and prints the updated rows.

| Package | Version | Licence | Source |
|---|---|---|---|
| cfgv | 3.5.0 | MIT | https://github.com/asottile/cfgv |
| contourpy | 1.4.0 | BSD-3-Clause | https://github.com/contourpy/contourpy |
| coverage | 7.18.0 | Apache-2.0 | https://github.com/coveragepy/coveragepy |
| cycler | 0.12.1 | BSD License | https://matplotlib.org/cycler/ |
| distlib | 0.4.5 | Python Software Foundation License | https://github.com/pypa/distlib |
| drjit | 1.5.0 | BSD License | https://github.com/mitsuba-renderer/drjit |
| filelock | 4.6.2 | MIT | https://github.com/tox-dev/filelock |
| fonttools | 4.69.1 | MIT | http://github.com/fonttools/fonttools |
| identify | 2.6.20 | MIT | https://github.com/pre-commit/identify |
| iniconfig | 2.3.1 | MIT | https://github.com/pytest-dev/iniconfig |
| kiwisolver | 1.5.1 | BSD License | https://github.com/nucleic/kiwi |
| matplotlib | 3.11.2 | Python Software Foundation License | https://matplotlib.org |
| mitsuba | 3.9.1 | BSD License | https://github.com/mitsuba-renderer/mitsuba3 |
| mujoco-core | 4.2.0 | Apache-2.0 | https://github.com/google-deepmind/mujoco |
| mypy | 1.15.0 | MIT License | https://www.mypy-lang.org/ |
| mypy_extensions | 1.2.0 | MIT | https://github.com/python/mypy_extensions |
| nodeenv | 1.12.0 | BSD License | https://github.com/ekalinin/nodeenv |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://numpy.org |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| pillow | 13.0.0 | MIT-CMU | https://python-pillow.org |
| pip | 26.0.1 | MIT | https://pip.pypa.io/ |
| pip-licenses | 6.0.2 | MIT | https://github.com/raimon49/pip-licenses |
| platformdirs | 4.16.0 | MIT | https://github.com/tox-dev/platformdirs |
| pluggy | 1.7.0 | MIT License | https://github.com/pytest-dev/pluggy |
| pre_commit | 4.7.0 | MIT | https://github.com/pre-commit/pre-commit |
| prettytable | 3.19.0 | BSD-3-Clause | https://github.com/prettytable/prettytable |
| Pygments | 2.21.0 | BSD-2-Clause | https://pygments.org |
| pyparsing | 3.3.4 | MIT | https://github.com/pyparsing/pyparsing/ |
| pytest | 9.2.0 | MIT | https://docs.pytest.org/en/latest/ |
| pytest-cov | 7.1.0 | MIT | https://pytest-cov.readthedocs.io/en/latest/changelog.html |
| python-dateutil | 4.0.0 | BSD-3-Clause | https://github.com/dateutil/dateutil |
| python-discovery | 1.9.14 | MIT | https://github.com/tox-dev/python-discovery |
| PyYAML | 6.0.5 | MIT License | https://pyyaml.org/ |
| ruff | 0.17.8 | MIT | https://docs.astral.sh/ruff |
| scipy | 1.18.1 | BSD License | https://scipy.org/ |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| tzdata | 2026.6 | Apache-2.0 | https://github.com/python/tzdata |
| virtualenv | 21.19.0 | MIT | https://github.com/pypa/virtualenv |
| wcwidth | 0.9.6 | MIT License | https://github.com/jquast/wcwidth |

## Packages without a declared licence

`pip-licenses` reports `UNKNOWN` when a package declares no licence. Such a package passes
the audit only if it is listed here at its exact version, with a permissive licence checked by
hand against its source distribution.

| Package | Version | Verified licence | Checked against |
|---|---|---|---|

No installed package reports `UNKNOWN` at present.

## Native components bundled inside wheels

Some permissively licensed wheels ship compiled libraries whose own licence is copyleft or
dual. The audit checks each package's declared licence, so these are recorded here instead
(project-owner decision, see `docs/ARCHITECTURE.md`). The full notices are in each wheel's
`.dist-info` licence files.

| Wheel | Component | Licence | Notes |
|---|---|---|---|
| numpy | libgfortran (in `numpy.libs/libscipy_openblas*.so`) | GPL-3.0-or-later WITH GCC-exception-3.1 | GCC runtime library, statically linked into OpenBLAS; the GCC Runtime Library Exception covers this use. |
| scipy | libgfortran (`scipy.libs/libgfortran*.so`) | GPL-3.0-or-later WITH GCC-exception-3.1 | Same runtime library, dynamically linked. |
| scipy | libquadmath (`scipy.libs/libquadmath*.so`) | LGPL-2.1-or-later | Unmodified, dynamically linked GCC support library. |
| mujoco-core | Eigen | MPL-2.0 | Header-only, built with `EIGEN_MPL2_ONLY` (no LGPL parts); file-level copyleft on Eigen's own files only. |
| mujoco-core | glslang | BSD-3-Clause, BSD-2-Clause, MIT, Apache-2.0, and GPL-3.0 with the Bison exception for Bison-generated files | Part of MuJoCo's rendering stack, never used here (no OpenGL). Upstream states Bison is no longer used. |
| mujoco-core | Open Sans and Font Awesome fonts | OFL-1.1 | Font licence: fonts may be bundled; modified fonts stay under OFL. Used only by MuJoCo's UI. |
| mujoco-core | SPIRV-Cross documentation, Font Awesome icons | CC-BY-4.0 | Attribution licence on non-code material. |
| pillow, matplotlib | FreeType | FTL or GPL-2.0 (dual) | Used under the BSD-style FreeType License. |
| matplotlib | Bundled fonts (three sets under OFL-1.1, BaKoMa, Bitstream Charter) | OFL-1.1, BaKoMa Fonts Licence, Bitstream-Charter | Font licences permitting redistribution of the unmodified fonts. |

The other bundled libraries listed in those notices use the permissive licences of the policy
(BSD, MIT, Apache-2.0, zlib, Qhull, libpng, public domain, CC0). Examples: OpenBLAS and LAPACK
in numpy and scipy; Abseil, libccd, Qhull, TinyXML2 and zlib in mujoco-core; OpenEXR in
mitsuba; the image libraries in pillow, where liblzma is public domain and zstd BSD.
