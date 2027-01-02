// SPDX-License-Identifier: Apache-2.0
// The kernels of tests/cluster_occupancy_runtime/check.cpp, for queries.c: each one by its address as `const void *`,
// the non-portable attribute on the two wide ones and the shared memory opt-in on the two big ones, as check.cpp sets
// them. nvcc builds it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "device_names.h"
#include "last_error.h"
thread_local int s[1];  // the kernels' extern __shared__ array: the queries run no kernel
#else
#include <cuda_runtime.h>
#endif

__global__ void k_plain(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_wide(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_big(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_bigwide(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void __cluster_dims__(2, 1, 1) k_fixed(int* p) { if (p) p[threadIdx.x] = 0; }
__global__ void __cluster_dims__(2, 2, 2) k_fixed8(int* p) { if (p) p[threadIdx.x] = 0; }

using Kernel = void (*)(int*);

static void allow_wide(Kernel k) {
#ifdef __CUDACC__
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#else
  emu::non_portable_clusters(k, true);  // what the line above sets on a GB10
#endif
}

// 0 plain, 1 wide, 2 big, 3 bigwide, 4 fixed, 5 fixed8.
extern "C" const void* occupancy_kernel(int which) {
  const Kernel all[] = {k_plain, k_wide, k_big, k_bigwide, k_fixed, k_fixed8};
  return which >= 0 && which < 6 ? reinterpret_cast<const void*>(all[which]) : nullptr;
}

// Returns the last error after the attributes, as check.cpp prints it.
extern "C" int occupancy_setup(void) {
  allow_wide(k_wide);
  allow_wide(k_bigwide);
  for (Kernel k : {k_big, k_bigwide}) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
  return int(cudaGetLastError());
}

extern "C" int occupancy_last_error(void) { return int(cudaGetLastError()); }
