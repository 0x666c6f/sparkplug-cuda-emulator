// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/hypot.h> in libcu++: its builtins of __builtin_hypotf go to emu/cccl_math.h,
// so that in a kernel hypot of float has the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_HYPOT_H
#define CUDA_EMU_CMATH_HYPOT_H

#if !__has_include_next(<cuda/std/__cmath/hypot.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_hypotf(...) CUDA_EMU_CCCL_ROUTE(__builtin_hypotf, hypotf, __VA_ARGS__)
#include_next <cuda/std/__cmath/hypot.h>
#undef __builtin_hypotf

#endif  // CUDA_EMU_CMATH_HYPOT_H
