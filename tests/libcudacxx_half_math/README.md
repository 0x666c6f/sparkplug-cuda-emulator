# libcu++ math of `__half` and `__nv_bfloat16` against GB10

libcu++ 3.5 (`cuda/std/cmath`) has overloads of `cuda::std` math for `__half` and `__nv_bfloat16`. `gb10.cu` is unchanged CUDA source
that calls 51 of them for both types: each one-argument function over all 65,536 words; `lrint`, `llrint`, `lround` and `llround` with NaN
and infinity left out (CUDA does not define their result); `frexp` and `modf` with both results; `ldexp`, `scalbn` and `scalbln` with 12
exponents from -1000 to 1000; the two-argument functions with 32 second operands (signed zeros, infinities, NaN, the ends of each range and
ordinary numbers); `remquo` with its quotient bits; `fma`, three-argument `hypot` and `lerp` with 64 operand pairs. It prints an FNV-1a
digest per function and type. On GB10 (gpuq jobs 2573 and 2581, the same output in both and on repeat) the digests are `gb10.json`.

Built as C++ with the emulator's headers and plain libcu++ includes, and linked with the simulator library (which holds libcu++'s FP32
functions in kernels, `emu/cccl_math.cpp`), `gb10.cu` runs what a kernel runs on the emulator. Each test checks one group, for both types,
in Debug and Release; its `_installed` twin does the same with the headers and the simulator library of the moved installed package.
Controls: `CCCL_DISABLE_FP16_SUPPORT` with `CCCL_DISABLE_BF16_SUPPORT` must stop the build in the compiler (a link failure does not
count), and one changed bit in the answers of each function and type must be refused for that function and type alone.

| Test | Functions |
|---|---|
| `libcudacxx_half_math_rounding` | ceil, floor, trunc, round, rint, nearbyint, frexp, modf, sqrt |

`lrint`, `llrint`, `lround` and `llround` are in no test yet: libcu++ computes them through `float` with GCC's builtins
(`__builtin_lrintf` and its kin), so the host's conversion answers. A `__nv_bfloat16` beyond the range of `long long` gives the saturated
integer on a GB10 and on an Arm host, and 0x8000000000000000 on an x86 host, so the emulator equals GB10 only on Arm. They wait for the same
routing of libcu++'s builtins to the GB10 functions as the functions below.

Not equal to GB10, and so in no test: `asin`, `asinh`, `atan`, `erfc`, `exp2`, `lgamma`, `log10`, `sinh`, `tan`, `tgamma` and `atan2`
of `__half`, `pow` of `__nv_bfloat16`, and `hypot` and `remquo` of both. libcu++ computes them through `float` with GCC's builtins
(`_CCCL_BUILTIN_ASINF` is `__builtin_asinf` for GCC), so the host's libm answers instead of GB10's device functions. `lerp` of both types is equal in an `-O3` build and not at `-O0`:
whether g++ fuses its multiply and add decides it, while nvcc fuses by default. `nexttoward` is not in `cuda::std` for device code with
nvcc 13.5.
