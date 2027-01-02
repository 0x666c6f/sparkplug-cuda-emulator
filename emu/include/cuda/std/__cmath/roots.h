// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/roots.h> in libcu++: its builtins of __builtin_cbrtf go to emu/cccl_math.h,
// so that in a kernel cbrt of float has the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_ROOTS_H
#define CUDA_EMU_CMATH_ROOTS_H

#if !__has_include_next(<cuda/std/__cmath/roots.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_cbrtf(...) CUDA_EMU_CCCL_ROUTE(__builtin_cbrtf, cbrtf, __VA_ARGS__)
#include_next <cuda/std/__cmath/roots.h>
#undef __builtin_cbrtf

#endif  // CUDA_EMU_CMATH_ROOTS_H
