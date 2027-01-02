// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/inverse_trigonometric_functions.h> in libcu++: its builtins of __builtin_asinf, __builtin_acosf, __builtin_atanf, __builtin_atan2f go to emu/cccl_math.h,
// so that in a kernel asin, acos, atan, atan2 of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_INVERSE_TRIGONOMETRIC_FUNCTIONS_H
#define CUDA_EMU_CMATH_INVERSE_TRIGONOMETRIC_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/inverse_trigonometric_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_asinf(...) CUDA_EMU_CCCL_ROUTE(__builtin_asinf, asinf, __VA_ARGS__)
#define __builtin_acosf(...) CUDA_EMU_CCCL_ROUTE(__builtin_acosf, acosf, __VA_ARGS__)
#define __builtin_atanf(...) CUDA_EMU_CCCL_ROUTE(__builtin_atanf, atanf, __VA_ARGS__)
#define __builtin_atan2f(...) CUDA_EMU_CCCL_ROUTE(__builtin_atan2f, atan2f, __VA_ARGS__)
#include_next <cuda/std/__cmath/inverse_trigonometric_functions.h>
#undef __builtin_asinf
#undef __builtin_acosf
#undef __builtin_atanf
#undef __builtin_atan2f

#endif  // CUDA_EMU_CMATH_INVERSE_TRIGONOMETRIC_FUNCTIONS_H
