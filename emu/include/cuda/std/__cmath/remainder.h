// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/remainder.h> in libcu++: its __builtin_remquof goes to emu/cccl_math.h,
// so that in a kernel remquo of float has the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_REMAINDER_H
#define CUDA_EMU_CMATH_REMAINDER_H

#if !__has_include_next(<cuda/std/__cmath/remainder.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_remquof(...) CUDA_EMU_CCCL_ROUTE(__builtin_remquof, remquof, __VA_ARGS__)
#include_next <cuda/std/__cmath/remainder.h>
#undef __builtin_remquof

#endif  // CUDA_EMU_CMATH_REMAINDER_H
