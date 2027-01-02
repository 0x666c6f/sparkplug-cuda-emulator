// SPDX-License-Identifier: Apache-2.0
// cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, value) on a GB10: the result and the last error for each
// value, and whether a cluster of 12 blocks (more than the portable 8) then launches. nvcc -std=c++17 -arch=sm_121a program.cu
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "launch_ex.h"
#include "device_names.h"
#else
#include <cuda_runtime.h>
#endif
#include <climits>
#include <cstdio>
#include <initializer_list>

#ifndef __CUDACC__
alignas(128) thread_local char region_bytes[65536];  // the emulator's blocks of a cluster are host threads, each with its shared memory here
static void region() { emu::shared_region(region_bytes, sizeof region_bytes); }
#endif

__global__ void wide() {}
__global__ void other() {}

static int launch(void (*kernel)(), unsigned blocks) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = blocks, attr.val.clusterDim.y = 1, attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(blocks), dim3(32), 0, nullptr, &attr, 1};
#ifndef __CUDACC__
  emu::blocks_together(blocks, region);
  region();
#endif
  const int e = int(cudaLaunchKernelEx(&cfg, kernel));
  const int s = int(cudaDeviceSynchronize());
  const int l = int(cudaGetLastError());
  printf("  launch %u: error %d, sync %d, last %d\n", blocks, e, s, l);
  return e;
}

int main(int argc, char**) {
  const bool wrong = argc == 2;  // emulator control only: no attribute after the error
  cudaFree(nullptr);
  launch(wide, 8);
  for (int value : {1, 0, 1, 2, -1, 12, INT_MAX, INT_MIN, 0}) {
    const int e = int(cudaFuncSetAttribute(wide, cudaFuncAttributeNonPortableClusterSizeAllowed, value));
    const int l = int(cudaGetLastError());
    printf("set %d: error %d, last %d\n", value, e, l);
    launch(wide, 8);
  }
  const int e1 = int(cudaFuncSetAttribute(wide, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  printf("allow again: error %d, last %d\n", e1, int(cudaGetLastError()));
  launch(wide, 12);
  printf("other kernel:\n");
  const int e2 = int(cudaFuncSetAttribute(other, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  printf("allow other: error %d, last %d\n", e2, int(cudaGetLastError()));
  launch(other, 12);
  cudaMalloc((void**)nullptr, 1);  // an error before the attribute
  const int e3 = wrong ? 0 : int(cudaFuncSetAttribute(wide, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  const int l3 = int(cudaGetLastError());
  printf("after an error: error %d, last %d\n", e3, l3);
  const int e4 = int(cudaFuncSetAttribute(wide, cudaFuncAttributeNonPortableClusterSizeAllowed, 0));
  printf("disallow: error %d, last %d\n", e4, int(cudaGetLastError()));
  // a launch of 12 now: kept for the GB10 only, as the emulator stops there
  if (argc > 2) launch(wide, 12);
  printf("end\n");
  return 0;
}
