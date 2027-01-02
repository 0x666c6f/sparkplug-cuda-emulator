# fp6_e2m3_scalar from a moved installation

`fp6_e2m3_scalar` replays scalar `__nv_fp6_e2m3`: its 12 numeric constructors and 16 conversion operators in the build tree against its GB10 capture (`tests/fp6_e2m3_scalar/gb10.json`). This test does the same with the
installed package: it installs the package, moves it, builds the unchanged CUDA source of `tests/fp6_e2m3_scalar` with
`find_package(cuda_emulator)` against the moved headers, and lets `tests/fp6_e2m3_scalar/check.py` judge the programs, with its GB10 golden and
its one-bit fault controls.

Control: the float constructor rounding toward zero instead of to nearest in the moved `cuda_fp6.h` must be refused, and the restored header must pass again. The shared driver is
`tests/small_float/relocated_twin.py`.
