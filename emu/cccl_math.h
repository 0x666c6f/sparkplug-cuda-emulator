// SPDX-License-Identifier: Apache-2.0
// The FP32 functions that libcu++'s <cuda/std/__cmath/...> headers and <cuda/__cmath/sincos.h> take from the compiler's builtins (__builtin_sinf, the
// others below, and __builtin_sincosf). In front of those
// headers, emu/include/cuda/std/__cmath/ sends each builtin here: in a kernel the function has the bits of a GB10 (emu/device_math.h, with
// CUDA_EMU_FTZ as nvcc -ftz=true), and on the host those of the host's C library, as nvcc's host code has them. So cuda::std::sin(float) and
// cuda::std::complex<float>, which calls it, give a kernel what a GB10 gives; so do remquo, with its quotient, fma, and lrint, llrint, lround and llround of float, which __half and __nv_bfloat16 take too. Not for -use_fast_math, whose __sinf and the like are other functions.
#ifndef CUDA_EMULATOR_CCCL_MATH_H
#define CUDA_EMULATOR_CCCL_MATH_H

#define CUDA_EMU_CCCL_MATH_UNARY(X) X(sinf) X(cosf) X(tanf) X(asinf) X(acosf) X(atanf) X(sinhf) X(coshf) X(tanhf) X(asinhf) X(acoshf) X(atanhf) \
  X(expf) X(exp2f) X(expm1f) X(logf) X(log10f) X(log2f) X(log1pf) X(cbrtf) X(erff) X(erfcf) X(tgammaf) X(lgammaf)
#define CUDA_EMU_CCCL_MATH_BINARY(X) X(atan2f) X(powf) X(hypotf)
#define CUDA_EMU_CCCL_MATH_TERNARY(X) X(fmaf)
// To a whole number of a type of its own: past the range the nearest end of it, for a NaN the least number, as a GB10 (the x86 C library gives the least number for both)
#define CUDA_EMU_CCCL_MATH_WHOLE(X) X(lrintf, long) X(llrintf, long long) X(lroundf, long) X(llroundf, long long)

namespace emu::cccl_math {
#define CUDA_EMU_CCCL_MATH_DECLARE1(name) float kernel_##name(float) noexcept; float kernel_##name##_ftz(float) noexcept;
#define CUDA_EMU_CCCL_MATH_DECLARE2(name) float kernel_##name(float, float) noexcept; float kernel_##name##_ftz(float, float) noexcept;
#define CUDA_EMU_CCCL_MATH_DECLARE3(name) float kernel_##name(float, float, float) noexcept; float kernel_##name##_ftz(float, float, float) noexcept;
CUDA_EMU_CCCL_MATH_UNARY(CUDA_EMU_CCCL_MATH_DECLARE1)
CUDA_EMU_CCCL_MATH_BINARY(CUDA_EMU_CCCL_MATH_DECLARE2)
CUDA_EMU_CCCL_MATH_TERNARY(CUDA_EMU_CCCL_MATH_DECLARE3)
#define CUDA_EMU_CCCL_MATH_DECLAREW(name, type) type kernel_##name(float) noexcept; type kernel_##name##_ftz(float) noexcept;
CUDA_EMU_CCCL_MATH_WHOLE(CUDA_EMU_CCCL_MATH_DECLAREW)
#undef CUDA_EMU_CCCL_MATH_DECLAREW
float kernel_remquof(float, float, int*) noexcept;  // its quotient bits are those of a GB10 in a kernel
float kernel_remquof_ftz(float, float, int*) noexcept;
void kernel_sincosf(float, float*, float*) noexcept;  // for cuda::sincos, which complex<float> takes for exp, sinh, cosh, polar and others
void kernel_sincosf_ftz(float, float*, float*) noexcept;
#undef CUDA_EMU_CCCL_MATH_DECLARE1
#undef CUDA_EMU_CCCL_MATH_DECLARE2
#undef CUDA_EMU_CCCL_MATH_DECLARE3
}  // namespace emu::cccl_math

#ifdef CUDA_EMU_FTZ
#define CUDA_EMU_CCCL_MATH(name) ::emu::cccl_math::kernel_##name##_ftz
#else
#define CUDA_EMU_CCCL_MATH(name) ::emu::cccl_math::kernel_##name
#endif
// What an overlay puts for a builtin: the builtin itself where the compiler evaluates a constant expression (libcu++'s exp2, lgamma,
// tgamma, hypot and fma are constexpr), else the function above. The builtin's name in its own macro is not replaced again.
#define CUDA_EMU_CCCL_ROUTE(builtin, name, ...) (__builtin_is_constant_evaluated() ? builtin(__VA_ARGS__) : CUDA_EMU_CCCL_MATH(name)(__VA_ARGS__))

#endif  // CUDA_EMULATOR_CCCL_MATH_H
