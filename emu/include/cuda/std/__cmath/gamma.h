// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/gamma.h> in libcu++: its builtins of __builtin_tgammaf, __builtin_lgammaf go to emu/cccl_math.h,
// so that in a kernel tgamma, lgamma of float have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CMATH_GAMMA_H
#define CUDA_EMU_CMATH_GAMMA_H

#if !__has_include_next(<cuda/std/__cmath/gamma.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_tgammaf(...) CUDA_EMU_CCCL_ROUTE(__builtin_tgammaf, tgammaf, __VA_ARGS__)
#define __builtin_lgammaf(...) CUDA_EMU_CCCL_ROUTE(__builtin_lgammaf, lgammaf, __VA_ARGS__)
#include_next <cuda/std/__cmath/gamma.h>
#undef __builtin_tgammaf
#undef __builtin_lgammaf

#endif  // CUDA_EMU_CMATH_GAMMA_H
