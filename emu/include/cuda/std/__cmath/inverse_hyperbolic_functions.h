// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/inverse_hyperbolic_functions.h> in libcu++: its builtins of __builtin_asinhf, __builtin_acoshf, __builtin_atanhf go to emu/cccl_math.h,
// so that in a kernel asinh, acosh, atanh of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H
#define CUDA_EMU_CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/inverse_hyperbolic_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_asinhf(...) CUDA_EMU_CCCL_ROUTE(__builtin_asinhf, asinhf, __VA_ARGS__)
#define __builtin_acoshf(...) CUDA_EMU_CCCL_ROUTE(__builtin_acoshf, acoshf, __VA_ARGS__)
#define __builtin_atanhf(...) CUDA_EMU_CCCL_ROUTE(__builtin_atanhf, atanhf, __VA_ARGS__)
#include_next <cuda/std/__cmath/inverse_hyperbolic_functions.h>
#undef __builtin_asinhf
#undef __builtin_acoshf
#undef __builtin_atanhf

#endif  // CUDA_EMU_CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H
