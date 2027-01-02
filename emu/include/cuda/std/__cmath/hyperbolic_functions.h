// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/hyperbolic_functions.h> in libcu++: its builtins of __builtin_sinhf, __builtin_coshf, __builtin_tanhf go to emu/cccl_math.h,
// so that in a kernel sinh, cosh, tanh of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_HYPERBOLIC_FUNCTIONS_H
#define CUDA_EMU_CMATH_HYPERBOLIC_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/hyperbolic_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_sinhf(...) CUDA_EMU_CCCL_ROUTE(__builtin_sinhf, sinhf, __VA_ARGS__)
#define __builtin_coshf(...) CUDA_EMU_CCCL_ROUTE(__builtin_coshf, coshf, __VA_ARGS__)
#define __builtin_tanhf(...) CUDA_EMU_CCCL_ROUTE(__builtin_tanhf, tanhf, __VA_ARGS__)
#include_next <cuda/std/__cmath/hyperbolic_functions.h>
#undef __builtin_sinhf
#undef __builtin_coshf
#undef __builtin_tanhf

#endif  // CUDA_EMU_CMATH_HYPERBOLIC_FUNCTIONS_H
