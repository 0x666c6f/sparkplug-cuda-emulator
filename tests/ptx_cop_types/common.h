// SPDX-License-Identifier: Apache-2.0
// The harness of hints.cu: the same source on a GB10 (nvcc) and on the emulator (translated inline PTX).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif
#ifdef __CUDACC__
#define HINTS_NOINLINE __noinline__
#else
#define HINTS_NOINLINE __attribute__((noinline))
#endif

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}
