# `cuda::std` cmath of CUDA's small floating-point types in a kernel behind cccl.h, with the answers of a GB10

`small_float_cmath.cu` takes, in a kernel and for every bit pattern of `__half` and `__nv_bfloat16` (65,536 each) and of `__nv_fp8_e4m3`, `__nv_fp8_e5m2` and `__nv_fp8_e8m0` (256 each): `cuda::std::bit_cast`, `isnan`, `isinf`, `isfinite`, `isnormal`, `signbit`, `fpclassify`, `fabs`, and `copysign` with a negative zero.

- **Emulator change:** emu/cccl.h no longer defines `CCCL_DISABLE_FP16_SUPPORT`, `_BF16_`, `_NVFP8_`, `_NVFP6_` and `_NVFP4_`, so libcu++, CUB and Thrust keep their support of these types (EMU-CCCL-SMALL-FLOAT-01). Before, none of this compiled behind nvcc.h and cccl.h.
- **GB10:** gate 2638, twice the same, every bit. **Python:** each word follows from the format: NaNs with all exponent bits set (only S.1111.111 for e4m3, which has no infinity; e8m0 has no sign and only 0xFF as NaN), and `fabs` of a 16-bit NaN is the canonical NaN 0x7FFF on a GB10.
- **Not here, and not coverage:** the FP6 and FP4 types. CCCL also switches them off when it takes the compiler for NVHPC, which it does behind nvcc.h. CUB and Thrust over these types (radix sort, reductions, sort) are Emu Small-Float Headers' tests; CUB's `DeviceReduce::Sum` of `__half` and `__nv_bfloat16` does not link yet (EMU-LCX-NV-TARGET-LINK-01).
- **Control:** `-DFAULT_NOSIGN` gives back the value itself for `fabs`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a small_float_cmath.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `cccl_small_float_cmath_replay` holds the answers to gb10.txt, `cccl_small_float_cmath_faults` builds the program with each of -DFAULT_NOSIGN and requires that each misses them,
and `cccl_small_float_cmath_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
