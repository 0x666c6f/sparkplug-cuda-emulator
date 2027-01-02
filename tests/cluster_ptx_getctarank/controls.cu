// Addresses that getctarank.shared::cluster has to refuse on the emulator, behind nvcc.h and tools/inline_ptx.py:
//   global   CUDA's cuda::ptx::getctarank of a global address
//   outside  the GB10 window word of rank 2 in a cluster of 2
//   inside   the GB10 window word of rank 1 in a cluster of 2, which is allowed: prints the ranks
#include "launch_ex.h"
#include <cuda/ptx>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "ptx_traps.h"  // marks the asm below for tools/inline_ptx.py
namespace ptx = cuda::ptx;
extern __shared__ uint32_t smem[];
__device__ uint32_t global_word;
__global__ void probe(uint32_t* out, int mode) {
  uint32_t rank = 0;
  if (mode == 0) rank = ptx::getctarank(ptx::space_cluster, &global_word);
  else {
    const uint32_t word = uint32_t(mode) * (1u << 24) + 1024u;
    asm("getctarank.shared::cluster.u32 %0, %1;" : "=r"(rank) : "r"(word));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = rank;
  ptx::barrier_cluster_arrive(); ptx::barrier_cluster_wait();
}
alignas(128) thread_local uint32_t smem[(20 * 1024 + 4096) / 4];  // as both.cu has it
int main(int argc, char** argv) {
  const int mode = argc == 2 && !std::strcmp(argv[1], "global") ? 0 : argc == 2 && !std::strcmp(argv[1], "outside") ? 2 : argc == 2 && !std::strcmp(argv[1], "inside") ? 1 : -1;
  if (mode < 0) return 2;
  const auto region = [] { emu::shared_region(smem, sizeof smem); };
  region(); emu::blocks_together(2u, region);
  uint32_t out[64] = {};
  cudaLaunchAttribute at[1] = {}; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(2); cfg.blockDim = dim3(32); cfg.dynamicSmemBytes = 64; cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, probe, out, mode);
  for (unsigned i = 0; i < 64; i += 32) std::printf("rank %u\n", out[i]);
  return 0;
}
