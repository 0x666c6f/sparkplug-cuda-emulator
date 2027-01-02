// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/rounding_functions.h> in libcu++: its __builtin_lrintf, __builtin_llrintf, __builtin_lroundf and __builtin_llroundf go to
// emu/cccl_math.h, so that in a kernel lrint, llrint, lround and llround of float, and of __half and __nv_bfloat16 that take them, have the answers of a GB10
// (past the range the nearest end of it), and on the host those of the host. The others are exact and stay the compiler's.
#ifndef CUDA_EMU_CMATH_ROUNDING_FUNCTIONS_H
#define CUDA_EMU_CMATH_ROUNDING_FUNCTIONS_H

#if !__has_include_next(<cuda/std/__cmath/rounding_functions.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_lrintf(...) CUDA_EMU_CCCL_ROUTE(__builtin_lrintf, lrintf, __VA_ARGS__)
#define __builtin_llrintf(...) CUDA_EMU_CCCL_ROUTE(__builtin_llrintf, llrintf, __VA_ARGS__)
#define __builtin_lroundf(...) CUDA_EMU_CCCL_ROUTE(__builtin_lroundf, lroundf, __VA_ARGS__)
#define __builtin_llroundf(...) CUDA_EMU_CCCL_ROUTE(__builtin_llroundf, llroundf, __VA_ARGS__)
#include_next <cuda/std/__cmath/rounding_functions.h>
#undef __builtin_lrintf
#undef __builtin_llrintf
#undef __builtin_lroundf
#undef __builtin_llroundf

#endif  // CUDA_EMU_CMATH_ROUNDING_FUNCTIONS_H
