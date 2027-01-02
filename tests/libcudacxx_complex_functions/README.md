# The functions of `complex<float>` in a kernel, with the bits of a GB10

`complex_functions.cu` calls, in a kernel and for 4,096 pairs of `complex<float>`: `abs`, `arg`, `exp`, `log`, `log10`, `sqrt`, `pow` with a real number on either side, `polar`, `sin`, `cos`, `sinh`, `cosh`, and `exp(w) * z`.

- **Emulator change:** libcu++ builds these from `cuda::std::exp`, `log`, `atan2`, `hypot`, `cuda::sincos` and the other FP32 functions. Those now have the GB10's bits in a kernel (see tests/libcudacxx_cmath_float), and so do these. Before, every one of them but `sqrt` differed from the GB10, in 188 to 655 of 2,048 rows.
- **Inputs:** finite and nonzero, signed zeros in one part, subnormals, and none whose result reaches 1e30. So no float operator in them gives a NaN or an infinity: NaN words that the host's operators give are unsupported (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01).
- **GB10:** gate 2462, twice the same, every bit. **Python:** every value is near `cmath` in double, and none is NaN.
- **Not here, and not coverage:**
  - `pow` of two complex numbers, `norm`, `/`, `asin`, `acos`, `atan`, `asinh`, `acosh` and `atanh`. In libcu++'s code of these, nvcc fuses a product and a sum into one rounding (`-fmad=true`), and the emulator rounds twice (docs/CCCL.md). With `nvcc -fmad=false` they have the emulator's bits on a GB10 (gates 2440, 2460).
  - `tan` and `tanh`, which take `expm1` (EMU-DM-EXPM1F-ERFF-GB10-01).
- **Control:** `-DFAULT_HOST` computes `polar` from the C library's `sinf` and `cosf`, as the emulator had it before, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a complex_functions.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_complex_functions_replay` holds the answers to gb10.txt, `libcudacxx_complex_functions_faults` builds the program with each of -DFAULT_HOST and requires that each misses them,
and `libcudacxx_complex_functions_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
