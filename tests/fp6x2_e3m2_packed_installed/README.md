# fp6x2_e3m2_packed from a moved installation

`fp6x2_e3m2_packed` replays packed `__nv_fp6x2_e3m2`: its constructors from `__half2`, `__nv_bfloat162`, `float2` and `double2` and its three conversion operators in the build tree against its GB10 capture (`tests/fp6x2_e3m2_packed/gb10.json`). This test does the same with the
installed package: it installs the package, moves it, builds the unchanged CUDA source of `tests/fp6x2_e3m2_packed` with
`find_package(cuda_emulator)` against the moved headers, and lets `tests/fp6x2_e3m2_packed/check.py` judge the programs, with its GB10 golden and
its one-bit fault controls.

Control: the float2 constructor rounding toward zero instead of to nearest in the moved `cuda_fp6.h` must be refused, and the restored header must pass again. The shared driver is
`tests/small_float/relocated_twin.py`.
