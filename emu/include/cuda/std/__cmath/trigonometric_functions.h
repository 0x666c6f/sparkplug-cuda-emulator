// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/trigonometric_functions.h> in libcu++: its builtins of __builtin_sinf, __builtin_cosf, __builtin_tanf go to emu/cccl_math.h,
// so that in a kernel sin, cos, tan of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_TRIGONOMETRIC_FUNCTIONS_H
#define CUDA_EMU_CMATH_TRIGONOMETRIC_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/trigonometric_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_sinf(...) CUDA_EMU_CCCL_ROUTE(__builtin_sinf, sinf, __VA_ARGS__)
#define __builtin_cosf(...) CUDA_EMU_CCCL_ROUTE(__builtin_cosf, cosf, __VA_ARGS__)
#define __builtin_tanf(...) CUDA_EMU_CCCL_ROUTE(__builtin_tanf, tanf, __VA_ARGS__)
#include_next <cuda/std/__cmath/trigonometric_functions.h>
#undef __builtin_sinf
#undef __builtin_cosf
#undef __builtin_tanf

#endif  // CUDA_EMU_CMATH_TRIGONOMETRIC_FUNCTIONS_H
