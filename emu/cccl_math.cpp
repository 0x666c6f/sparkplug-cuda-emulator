// SPDX-License-Identifier: Apache-2.0
// The functions of cccl_math.h (kernel_ and the name, as device_math.h makes the names themselves macros): in a kernel those of device_math.h, else those of the host's C library. cccl_math_ftz.cpp has the same with
// CUDA_EMU_FTZ, the functions of nvcc -ftz=true.
#include <math.h>

#include "cccl_math.h"
#include "cuda_emu.h"

#ifndef CUDA_EMU_CCCL_MATH_SUFFIX
#define CUDA_EMU_CCCL_MATH_SUFFIX
#endif
#define CUDA_EMU_CCCL_MATH_JOIN2(a, b) a##b
#define CUDA_EMU_CCCL_MATH_JOIN(a, b) CUDA_EMU_CCCL_MATH_JOIN2(a, b)

namespace {
// The host's functions, taken before device_math.h makes their names macros.
#define CUDA_EMU_CCCL_MATH_HOST1(name) float host_##name(float x) { return ::name(x); }
#define CUDA_EMU_CCCL_MATH_HOST2(name) float host_##name(float x, float y) { return ::name(x, y); }
CUDA_EMU_CCCL_MATH_UNARY(CUDA_EMU_CCCL_MATH_HOST1)
CUDA_EMU_CCCL_MATH_BINARY(CUDA_EMU_CCCL_MATH_HOST2)
#define CUDA_EMU_CCCL_MATH_HOST3(name) float host_##name(float x, float y, float z) { return ::name(x, y, z); }
CUDA_EMU_CCCL_MATH_TERNARY(CUDA_EMU_CCCL_MATH_HOST3)
float host_remquof(float x, float y, int* q) { return ::remquof(x, y, q); }
void host_sincosf(float x, float* s, float* c) { ::sincosf(x, s, c); }
#define CUDA_EMU_CCCL_MATH_HOSTW(name, type) type host_##name(float x) { return ::name(x); }
CUDA_EMU_CCCL_MATH_WHOLE(CUDA_EMU_CCCL_MATH_HOSTW)
bool in_kernel() { return emu::B.cur && emu::B.cur->state == emu::RUN; }
}  // namespace

#include "device_math.h"

namespace emu::cccl_math {
#define CUDA_EMU_CCCL_MATH_DEFINE1(name) \
  float CUDA_EMU_CCCL_MATH_JOIN(kernel_##name, CUDA_EMU_CCCL_MATH_SUFFIX)(float x) noexcept { return in_kernel() ? cuda_emu_##name(x) : host_##name(x); }
#define CUDA_EMU_CCCL_MATH_DEFINE2(name) \
  float CUDA_EMU_CCCL_MATH_JOIN(kernel_##name, CUDA_EMU_CCCL_MATH_SUFFIX)(float x, float y) noexcept { return in_kernel() ? cuda_emu_##name(x, y) : host_##name(x, y); }
CUDA_EMU_CCCL_MATH_UNARY(CUDA_EMU_CCCL_MATH_DEFINE1)
CUDA_EMU_CCCL_MATH_BINARY(CUDA_EMU_CCCL_MATH_DEFINE2)
#define CUDA_EMU_CCCL_MATH_DEFINE3(name) \
  float CUDA_EMU_CCCL_MATH_JOIN(kernel_##name, CUDA_EMU_CCCL_MATH_SUFFIX)(float x, float y, float z) noexcept { return in_kernel() ? cuda_emu_##name(x, y, z) : host_##name(x, y, z); }
CUDA_EMU_CCCL_MATH_TERNARY(CUDA_EMU_CCCL_MATH_DEFINE3)
#define CUDA_EMU_CCCL_MATH_DEFINEW(name, type) \
  type CUDA_EMU_CCCL_MATH_JOIN(kernel_##name, CUDA_EMU_CCCL_MATH_SUFFIX)(float x) noexcept { return in_kernel() ? cuda_emu_##name(x) : host_##name(x); }
CUDA_EMU_CCCL_MATH_WHOLE(CUDA_EMU_CCCL_MATH_DEFINEW)
float CUDA_EMU_CCCL_MATH_JOIN(kernel_remquof, CUDA_EMU_CCCL_MATH_SUFFIX)(float x, float y, int* q) noexcept { return in_kernel() ? cuda_emu_remquof(x, y, q) : host_remquof(x, y, q); }
void CUDA_EMU_CCCL_MATH_JOIN(kernel_sincosf, CUDA_EMU_CCCL_MATH_SUFFIX)(float x, float* s, float* c) noexcept {
  if (in_kernel()) cuda_emu_sincosf(x, s, c); else host_sincosf(x, s, c);
}
}  // namespace emu::cccl_math
