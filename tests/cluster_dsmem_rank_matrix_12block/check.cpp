// SPDX-License-Identifier: Apache-2.0
// Every rank of a 12-block cluster maps the first and the last byte of its dynamic shared memory to every rank with
// __cluster_map_shared_rank, in 2 clusters of 12. For each of the 24 mappings a block records one word:
//   bits 0-7   __cluster_query_shared_rank of the mapped pointer
//   bit  8     __isClusterShared, bit 9 __isCtaShared
//   bit  10    mapping it back to the own rank gives the original pointer
//   bit  11    mapping it to rank t+1 and back to t gives the same pointer
//   bits 16-23 the byte read through it (each block's bytes hold its own number and the offset)
// The control maps to rank t+1 where it means t.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kRanks = 12, kBlocks = 2 * kRanks, kBytes = 200, kRecord = 2 * kRanks;
__host__ __device__ unsigned offset_of(unsigned half) { return half ? kBytes - 1 : 0; }  // the first and the last byte

#ifdef __CUDACC__
extern __shared__ __align__(16) unsigned char smem[];
#else
alignas(128) thread_local unsigned char smem[8192];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ unsigned char byte_of(unsigned block, unsigned offset) { return static_cast<unsigned char>(block * 9 + offset); }

KERNEL void matrix_kernel(uint32_t* out, bool wrong) {
  const unsigned block = blockIdx.x, rank = __clusterRelativeBlockRank();
  for (unsigned i = threadIdx.x; i < kBytes; i += blockDim.x) smem[i] = byte_of(block, i);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x < kRecord) {
    const unsigned t = threadIdx.x % kRanks, offset = offset_of(threadIdx.x / kRanks);
    void* const own = smem + offset;
    const unsigned to = wrong ? (t + 1) % kRanks : t;
    void* const p = __cluster_map_shared_rank(own, to);
    const bool back = __cluster_map_shared_rank(p, rank) == own;
    const bool chain = __cluster_map_shared_rank(__cluster_map_shared_rank(p, (to + 1) % kRanks), to) == p;
    out[block * kRecord + threadIdx.x] = __cluster_query_shared_rank(p) | (__isClusterShared(p) ? 1u << 8 : 0) |
                                         (__isCtaShared(p) ? 1u << 9 : 0) | (back ? 1u << 10 : 0) | (chain ? 1u << 11 : 0) |
                                         uint32_t(*static_cast<const unsigned char*>(p)) << 16;
  }
  __cluster_barrier_arrive();  // no block leaves while another may still read its memory
  __cluster_barrier_wait();
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<uint32_t> run(bool wrong) {
  std::vector<uint32_t> out(kBlocks * kRecord, 0);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(32), kBytes, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaFuncSetAttribute(matrix_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, matrix_kernel, d, wrong), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(matrix_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, matrix_kernel, out.data(), wrong) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

uint32_t expected(unsigned block, unsigned slot, unsigned to) {
  const unsigned rank = block % kRanks, offset = offset_of(slot / kRanks);
  return to | (1u << 8) | (to == rank ? 1u << 9 : 0) | (1u << 10) | (1u << 11) | uint32_t(byte_of(block - rank + to, offset)) << 16;
}

}  // namespace

// --capture prints each block's record; --wrong-rank maps to rank t+1 where it means t.
int main(int argc, char** argv) {
  bool capture = false, wrong = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong && std::strcmp(argv[i], "--wrong-rank") == 0) wrong = true;
    else return 2;
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  const std::vector<uint32_t> out = run(wrong);
  unsigned differ = 0;
  for (unsigned block = 0; block < kBlocks; ++block) {
    const uint32_t* r = out.data() + block * kRecord;
    if (capture) {
      std::printf("BLOCK %s %u", wrong ? "wrong-rank" : "boundary", block);
      for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", r[i]);
      std::putchar('\n');
    }
    for (unsigned i = 0; i < kRecord; ++i) {
      const unsigned t = i % kRanks, to = wrong ? (t + 1) % kRanks : t;
      if (r[i] != expected(block, i, to)) {
        std::fprintf(stderr, "ERROR block %u mapping %u is %08x, not %08x\n", block, i, r[i], expected(block, i, to));
        return 2;
      }
      differ += r[i] != expected(block, i, t);
    }
  }
  if (wrong) {
    std::fprintf(stderr, "FAIL: %u of 576 mappings differ from the intended ranks\n", differ);
    return differ ? 1 : 2;
  }
  std::printf("cluster_dsmem_rank_matrix_12block: 576 mappings of the first and last byte to every rank, with queries, "
              "round trips and the byte read, 2 clusters of 12\n");
  return 0;
}
