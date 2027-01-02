// SPDX-License-Identifier: Apache-2.0
// The harness of weak.cu: the same source on a GB10 (nvcc) and on the emulator (translated inline PTX).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define WEAK_NOINLINE __noinline__
#else
#include "cuda_builtins.h"
#include "ptx_inline.h"
#include "ptx_traps.h"
#define WEAK_NOINLINE __attribute__((noinline))
#endif

// The state-space addresses of the shared, local and constant copies of the input.
struct Windows {
  uint64_t shared, local, konst;
};

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}
