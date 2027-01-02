// SPDX-License-Identifier: Apache-2.0
// The split cluster barrier with 4 warps per block in 2 clusters of 12 blocks. Warp w of rank r stores its 32 words
// into the shared memory of rank (r + 1 + w) mod 12, arrives with __cluster_barrier_arrive() (which releases them),
// adds up its own block's words while the others arrive, waits with __cluster_barrier_wait() and then reads the 128
// words that arrived in its own block. Warps arrive in reverse order: warp 3 first, warp 0 last.
// The control (--relaxed, emulator only) arrives with __cluster_barrier_arrive_relaxed() and no fence: the stores
// are then not ordered, and the emulator's race check must stop the launch.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "shared_races.h"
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

constexpr unsigned kRanks = 12;
constexpr unsigned kBlocks = 2 * kRanks;
constexpr unsigned kThreads = 128;
constexpr unsigned kRecord = kThreads + 4;  // the 128 words that arrived, then each warp's local sum

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t seed(unsigned block, unsigned t) { return 0x01000000u * (block + 1) + t; }
__host__ __device__ uint32_t value(unsigned sender, unsigned t) { return 0xB0000000u | (sender << 16) | (t * 0x81u); }

KERNEL void split_kernel(uint32_t* out, bool relaxed) {
  const unsigned block = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
  const unsigned rank = __clusterRelativeBlockRank();
  uint32_t* const inbox = smem + kThreads;  // words 128..255 receive, words 0..127 are the block's own
  smem[t] = seed(block, t);
  inbox[t] = 0;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  for (unsigned turn = 0; turn < 4; ++turn) {
    if (warp == 3 - turn) {  // warp 3 stores and arrives first
      auto* to = static_cast<uint32_t*>(__cluster_map_shared_rank(inbox, (rank + 1 + warp) % kRanks));
      // Rank r's warp w lands in words 32w.. of rank r+1+w; each receiver gets each warp index from one sender.
      to[32 * warp + lane] = value(block, t);
      if (relaxed) __cluster_barrier_arrive_relaxed();
      else __cluster_barrier_arrive();
    }
    __syncthreads();
  }
  uint32_t sum = 0;
  for (unsigned i = 0; i < 32; ++i) sum += smem[32 * warp + i];
  __cluster_barrier_wait();

  out[block * kRecord + t] = inbox[t];
  if (lane == 0) out[block * kRecord + kThreads + warp] = sum;
  __cluster_barrier_arrive();  // no block leaves while another may still store into it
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

std::vector<uint32_t> run(bool relaxed) {
  std::vector<uint32_t> out(kBlocks * kRecord, 0);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(kThreads), 2 * kThreads * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaFuncSetAttribute(split_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, split_kernel, d, relaxed), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(split_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, split_kernel, out.data(), relaxed) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
  if (!emu::shared_accesses_checked()) {
    std::fputs("ERROR the race check checked nothing\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

}  // namespace

// --capture prints each block's record; --relaxed (emulator only) arrives relaxed, without a fence.
int main(int argc, char** argv) {
  bool capture = false, relaxed = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!relaxed && std::strcmp(argv[i], "--relaxed") == 0) relaxed = true;
    else return 2;
  }
#ifdef __CUDACC__
  if (relaxed) return 2;
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  const std::vector<uint32_t> out = run(relaxed);
  for (unsigned block = 0; block < kBlocks; ++block) {
    const uint32_t* r = out.data() + block * kRecord;
    if (capture) {
      std::printf("BLOCK %u", block);
      for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", r[i]);
      std::putchar('\n');
    }
    const unsigned rank = block % kRanks, base = block - rank;
    for (unsigned i = 0; i < kRecord; ++i) {
      uint32_t want;
      if (i < kThreads) {
        const unsigned w = i / 32, sender = base + (rank + kRanks - 1 - w) % kRanks;
        want = value(sender, i);
      } else {
        want = 0;
        for (unsigned k = 0; k < 32; ++k) want += seed(block, 32 * (i - kThreads) + k);
      }
      if (r[i] != want) {
        std::fprintf(stderr, "ERROR block %u word %u is %08x, not %08x\n", block, i, r[i], want);
        return 1;
      }
    }
  }
  std::printf("cluster_dsmem_split_warps_12block: 4 warps per block stored 3072 words into other blocks before a split "
              "arrival, 96 local sums, 2 clusters of 12\n");
  return 0;
}
