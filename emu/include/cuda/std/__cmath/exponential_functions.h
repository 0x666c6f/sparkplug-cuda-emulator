// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/exponential_functions.h> in libcu++: its builtins of __builtin_expf, __builtin_exp2f, __builtin_expm1f, __builtin_powf go to emu/cccl_math.h,
// so that in a kernel exp, exp2, expm1, pow of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_EXPONENTIAL_FUNCTIONS_H
#define CUDA_EMU_CMATH_EXPONENTIAL_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/exponential_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_expf(...) CUDA_EMU_CCCL_ROUTE(__builtin_expf, expf, __VA_ARGS__)
#define __builtin_exp2f(...) CUDA_EMU_CCCL_ROUTE(__builtin_exp2f, exp2f, __VA_ARGS__)
#define __builtin_expm1f(...) CUDA_EMU_CCCL_ROUTE(__builtin_expm1f, expm1f, __VA_ARGS__)
#define __builtin_powf(...) CUDA_EMU_CCCL_ROUTE(__builtin_powf, powf, __VA_ARGS__)
#include_next <cuda/std/__cmath/exponential_functions.h>
#undef __builtin_expf
#undef __builtin_exp2f
#undef __builtin_expm1f
#undef __builtin_powf

#endif  // CUDA_EMU_CMATH_EXPONENTIAL_FUNCTIONS_H
