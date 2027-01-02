// SPDX-License-Identifier: Apache-2.0
// The control of cluster_schedule_orders_06 (as in cluster_schedule_orders_02): tickets in the order the blocks of a cluster arrive. In each cluster of
// 4 every block's thread 0 takes a ticket with atomicAdd on rank 0's shared counter, and each block writes its
// ticket. CUDA promises no order of the blocks, so the tickets may differ from one schedule to another, and
// orders.py has to see that they do.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#include "launch_ex.h"
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void tickets(uint32_t* out) {
  extern __shared__ uint32_t counter[];
  if (threadIdx.x == 0) counter[0] = 0;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) out[blockIdx.x] = atomicAdd(static_cast<uint32_t*>(__cluster_map_shared_rank(counter, 0)), 1u);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

#ifndef __CUDACC__
alignas(128) thread_local uint32_t counter[4096];
#endif

int main() {
  constexpr unsigned kBlocks = 64;
  std::vector<uint32_t> host(kBlocks, 0);
  uint32_t* out = host.data();
#ifdef __CUDACC__
  cudaMalloc(&out, kBlocks * 4);
#else
  emu::blocks_together(4, [] { emu::shared_region(counter, sizeof counter); });
  emu::shared_region(counter, sizeof counter);
#endif
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = 4, a.val.clusterDim.y = 1, a.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(32), 64, nullptr, &a, 1};
  if (cudaLaunchKernelEx(&cfg, tickets, out) != cudaSuccess) return 2;
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  cudaMemcpy(host.data(), out, kBlocks * 4, cudaMemcpyDeviceToHost);
#endif
  std::printf("TICKETS");
  for (unsigned b = 0; b < kBlocks; ++b) std::printf(" %u", host[b]);
  std::printf("\n");
  return 0;
}
