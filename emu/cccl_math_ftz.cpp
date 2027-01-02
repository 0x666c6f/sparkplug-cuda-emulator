// SPDX-License-Identifier: Apache-2.0
// cccl_math.cpp with CUDA_EMU_FTZ: the functions of nvcc -ftz=true, as name_ftz.
#define CUDA_EMU_FTZ
#define CUDA_EMU_CCCL_MATH_SUFFIX _ftz
#include "cccl_math.cpp"
