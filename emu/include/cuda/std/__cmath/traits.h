// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/traits.h> in libcu++. For g++ its isgreater, isgreaterequal, isless, islessequal and islessgreater take the compiler's builtins, or in CUDA 13.0 the C++ library's
// functions, which see a subnormal float where a GPU with -ftz=true has 0. With CUDA_EMU_FTZ they compare 0 here too, also where the other operand is a double or a whole number and the float
// becomes a double: a GPU takes the 0 before that. A subnormal double stays. isunordered asks for NaNs alone, so its answers stay.
#ifndef CUDA_EMU_CMATH_TRAITS_H
#define CUDA_EMU_CMATH_TRAITS_H

#if !__has_include_next(<cuda/std/__cmath/traits.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#ifdef CUDA_EMU_FTZ
#include <math.h>  // first, with <cmath> in it, so that their own uses of the builtins stay as they are
#include_next <cuda/std/__type_traits/promote.h>
constexpr float cuda_emu_ftz_operand(float x) { return x > -0x1p-126f && x < 0x1p-126f ? 0.0f : x; }
template <class T> constexpr T cuda_emu_ftz_operand(T x) { return x; }
// libcu++ casts both operands to __promote_t of their types. This type in the place of float and double sees each operand before the cast, and picks the comparisons below.
template <class T> struct cuda_emu_ftz_number {
  T value;
  template <class U> constexpr explicit cuda_emu_ftz_number(U x) : value(cuda_emu_ftz_operand(static_cast<T>(cuda_emu_ftz_operand(x)))) {}
  constexpr operator T() const { return value; }  // for isunordered, which takes isnan of both
};
template <class T> struct cuda_emu_ftz_type { typedef T type; };
template <> struct cuda_emu_ftz_type<float> { typedef cuda_emu_ftz_number<float> type; };
template <> struct cuda_emu_ftz_type<double> { typedef cuda_emu_ftz_number<double> type; };
template <class T, class U> using cuda_emu_ftz_promote_t = typename cuda_emu_ftz_type<cuda::std::__promote_t<T, U>>::type;
#define CUDA_EMU_FTZ_COMPARE(name, builtin) \
  template <class T> constexpr bool name(::cuda_emu_ftz_number<T> x, ::cuda_emu_ftz_number<T> y) { return builtin(x.value, y.value); }
#if CCCL_VERSION < 3001000  // it calls ::isgreater
CUDA_EMU_FTZ_COMPARE(isgreater, __builtin_isgreater)
CUDA_EMU_FTZ_COMPARE(isgreaterequal, __builtin_isgreaterequal)
CUDA_EMU_FTZ_COMPARE(isless, __builtin_isless)
CUDA_EMU_FTZ_COMPARE(islessequal, __builtin_islessequal)
CUDA_EMU_FTZ_COMPARE(islessgreater, __builtin_islessgreater)
#else  // cuda::std::__host_isgreater
_CCCL_BEGIN_NAMESPACE_CUDA_STD
CUDA_EMU_FTZ_COMPARE(__host_isgreater, __builtin_isgreater)
CUDA_EMU_FTZ_COMPARE(__host_isgreaterequal, __builtin_isgreaterequal)
CUDA_EMU_FTZ_COMPARE(__host_isless, __builtin_isless)
CUDA_EMU_FTZ_COMPARE(__host_islessequal, __builtin_islessequal)
CUDA_EMU_FTZ_COMPARE(__host_islessgreater, __builtin_islessgreater)
_CCCL_END_NAMESPACE_CUDA_STD
#endif
#undef CUDA_EMU_FTZ_COMPARE
#define __promote_t cuda_emu_ftz_promote_t
#endif

#include_next <cuda/std/__cmath/traits.h>

#if defined(CUDA_EMU_FTZ) && CCCL_VERSION >= 3001000 && !defined(_CCCL_BUILTIN_ISGREATER)
#error "this libcu++ writes its float comparisons in a way that the emulator does not know, so with CUDA_EMU_FTZ they would keep subnormal numbers"
#endif

#undef __promote_t

#endif
