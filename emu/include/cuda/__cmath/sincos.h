// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/__cmath/sincos.h> in libcu++: its __builtin_sincosf goes to emu/cccl_math.h, so that in a kernel cuda::sincos of float, and the
// functions of complex<float> that take it, have the bits of a GB10, and on the host those of the host.
#ifndef CUDA_EMU_CUDA_CMATH_SINCOS_H
#define CUDA_EMU_CUDA_CMATH_SINCOS_H

#if !__has_include_next(<cuda/__cmath/sincos.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#include "cccl_math.h"
#define __builtin_sincosf(...) CUDA_EMU_CCCL_ROUTE(__builtin_sincosf, sincosf, __VA_ARGS__)
#include_next <cuda/__cmath/sincos.h>
#undef __builtin_sincosf

#endif  // CUDA_EMU_CUDA_CMATH_SINCOS_H
