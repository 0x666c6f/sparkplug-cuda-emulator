# fp8_e5m2_scalar from a moved installation

`fp8_e5m2_scalar` replays scalar `__nv_fp8_e5m2`: its 12 numeric constructors and 16 conversion operators in the build tree against its GB10 capture (`tests/fp8_e5m2_scalar/gb10.json`). This test does the same with the
installed package: it installs the package, moves it, builds the unchanged CUDA source of `tests/fp8_e5m2_scalar` with
`find_package(cuda_emulator)` against the moved headers, and lets `tests/fp8_e5m2_scalar/check.py` judge the programs, with its GB10 golden and
its one-bit fault controls.

Control: the float constructor with `__NV_NOSAT` instead of `__NV_SATFINITE` in the moved `cuda_fp8.h` must be refused, and the restored header must pass again. The shared driver is
`tests/small_float/relocated_twin.py`.
