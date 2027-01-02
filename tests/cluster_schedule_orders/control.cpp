// SPDX-License-Identifier: Apache-2.0
// The control of cluster_schedule_orders: a kernel whose result depends on the schedule. In each cluster of 4 every
// block's thread 0 swaps its own number into rank 0's shared word with atomicCAS if the word is still 0; after the
// cluster barrier rank 0 writes which block came first. No order of the blocks or warps is promised, so the winners
// may differ from one schedule to another, and orders.py has to see that they do.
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

__global__ void first_in_cluster(uint32_t* out) {
  extern __shared__ uint32_t word[];
  const unsigned rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0) word[0] = 0;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) atomicCAS(static_cast<uint32_t*>(__cluster_map_shared_rank(word, 0)), 0u, blockIdx.x + 1u);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0 && rank == 0) out[blockIdx.x / 4] = word[0];
}

#ifndef __CUDACC__
alignas(128) thread_local uint32_t word[4096];
#endif

int main() {
  constexpr unsigned kBlocks = 64, kClusters = kBlocks / 4;
  std::vector<uint32_t> host(kClusters, 0);
  uint32_t* out = host.data();
#ifdef __CUDACC__
  cudaMalloc(&out, kClusters * 4);
  cudaMemset(out, 0, kClusters * 4);
#else
  emu::blocks_together(4, [] { emu::shared_region(word, sizeof word); });
  emu::shared_region(word, sizeof word);
#endif
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = 4, a.val.clusterDim.y = 1, a.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(64), 64, nullptr, &a, 1};
  if (cudaLaunchKernelEx(&cfg, first_in_cluster, out) != cudaSuccess) return 2;
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  cudaMemcpy(host.data(), out, kClusters * 4, cudaMemcpyDeviceToHost);
#endif
  std::printf("FIRST");
  for (unsigned c = 0; c < kClusters; ++c) std::printf(" %u", host[c] - 1 - 4 * c);  // the rank that came first
  std::printf("\n");
  return 0;
}
