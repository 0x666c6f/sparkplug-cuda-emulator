// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/logarithms.h> in libcu++: its builtins of __builtin_logf, __builtin_log10f, __builtin_log2f, __builtin_log1pf go to emu/cccl_math.h,
// so that in a kernel log, log10, log2, log1p of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_LOGARITHMS_H
#define CUDA_EMU_CMATH_LOGARITHMS_H

#if !__has_include_next(<cuda/std/__cmath/logarithms.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_logf(...) CUDA_EMU_CCCL_ROUTE(__builtin_logf, logf, __VA_ARGS__)
#define __builtin_log10f(...) CUDA_EMU_CCCL_ROUTE(__builtin_log10f, log10f, __VA_ARGS__)
#define __builtin_log2f(...) CUDA_EMU_CCCL_ROUTE(__builtin_log2f, log2f, __VA_ARGS__)
#define __builtin_log1pf(...) CUDA_EMU_CCCL_ROUTE(__builtin_log1pf, log1pf, __VA_ARGS__)
#include_next <cuda/std/__cmath/logarithms.h>
#undef __builtin_logf
#undef __builtin_log10f
#undef __builtin_log2f
#undef __builtin_log1pf

#endif  // CUDA_EMU_CMATH_LOGARITHMS_H
