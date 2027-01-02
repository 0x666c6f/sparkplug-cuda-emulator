// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/error_functions.h> in libcu++: its builtins of __builtin_erff, __builtin_erfcf go to emu/cccl_math.h,
// so that in a kernel erf, erfc of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_ERROR_FUNCTIONS_H
#define CUDA_EMU_CMATH_ERROR_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/error_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_erff(...) CUDA_EMU_CCCL_ROUTE(__builtin_erff, erff, __VA_ARGS__)
#define __builtin_erfcf(...) CUDA_EMU_CCCL_ROUTE(__builtin_erfcf, erfcf, __VA_ARGS__)
#include_next <cuda/std/__cmath/error_functions.h>
#undef __builtin_erff
#undef __builtin_erfcf

#endif  // CUDA_EMU_CMATH_ERROR_FUNCTIONS_H
