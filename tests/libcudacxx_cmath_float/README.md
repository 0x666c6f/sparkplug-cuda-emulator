# The FP32 functions of `<cuda/std/cmath>` in a kernel, with the bits of a GB10

`cmath_float.cu` calls 25 functions of `<cuda/std/cmath>` for `float` in a kernel, on 8,192 numbers: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp`, `exp2`, `log`, `log10`, `log2`, `log1p`, `cbrt`, `erfc`, `tgamma`, `lgamma`, `atan2`, `pow` and `hypot`. It also calls `cuda::sincos`. The same calls on the host are checked against the C library.

- **Emulator change:** libcu++ computes these with the compiler's builtins (`__builtin_sinf` and the like), which gave a kernel the host's bits. `emu/include/cuda/std/__cmath/` (10 headers) and `emu/include/cuda/__cmath/sincos.h` now stand in front of libcu++'s own and send each builtin to `emu/cccl_math.h`. In a kernel that gives the GB10's function of `emu/device_math.h` (its `-ftz=true` form with `CUDA_EMU_FTZ`); on the host it gives the C library, as nvcc's host code has it. device_math.h itself is unchanged and its macros stay out of libcu++.
- **Inputs:** from -10 to 10, from 1e-8 to 30 with both signs, and from 0 to 4; NaN where a function has no value, as for `asin(2)`.
- **GB10:** gate 2462, twice the same, every bit, NaNs too. **Python:** every value is within the maximum ulp error that the CUDA Programming Guide gives for its function (lgamma outside [-10.001, -2.264], tgamma away from its poles), and every host call has the C library's bits.
- **Not here:** `expm1` and `erf`, whose device_math.h functions differ from the GB10 in 5,340 and 9,673 of 65,536 inputs by 1 or 2 ulp (EMU-DM-EXPM1F-ERFF-GB10-01, Emu Device Math). Nor `-ftz=true` or `-use_fast_math`, which no test here compiles.
- **Control:** `-DFAULT_SWAP` swaps the answers of `log2` and `log10`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cmath_float.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cmath_float_replay` holds the answers to gb10.txt, `libcudacxx_cmath_float_faults` builds the program with each of -DFAULT_SWAP and requires that each misses them,
and `libcudacxx_cmath_float_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
