// SPDX-License-Identifier: Apache-2.0
// atomicCAS on 16-bit words (unsigned short) of another block's shared memory through __cluster_map_shared_rank.
// Ranks 0 and 1 of each 4-block cluster work on ranks 2 and 3: each calls atomicCAS on the low and on the high half
// of word 1 (the halves of one 32-bit word), once with the half's exact seed (swaps) and once with one bit flipped
// (keeps). A 16-bit CAS must touch only its own half: the other half and words 0 and 2 stay as they were.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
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

constexpr unsigned kClusterBlocks = 4, kGridBlocks = 8, kWords = 3;

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

struct Record {
  uint32_t local[kWords];
  uint16_t old_value[2];  // low half, high half
  uint32_t mapping_ok;
};

__host__ __device__ uint32_t seed(unsigned block, unsigned w) { return 0x8000A000u | (block << 20) | (w << 16) | (block << 4) | w; }
__host__ __device__ uint16_t half_of(uint32_t word, unsigned h) { return static_cast<uint16_t>(word >> (16 * h)); }
// Rank 0 compares with the exact half and swaps; rank 1 compares with bit 15 flipped and keeps.
__host__ __device__ uint16_t compare(unsigned rank, uint16_t seen) { return rank ? static_cast<uint16_t>(seen ^ 0x8000u) : seen; }
__host__ __device__ uint16_t swap_value(unsigned caller, unsigned h) { return static_cast<uint16_t>(0xC100u | (caller << 4) | h); }

KERNEL void cas16_kernel(Record* records, bool wrong_peer) {
  const unsigned block = blockIdx.x, rank = __clusterRelativeBlockRank();
  if (threadIdx.x == 0)
    for (unsigned w = 0; w < kWords; ++w) smem[w] = seed(block, w);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    Record& record = records[block];
    record.mapping_ok = 1;
    if (rank < 2) {
      const unsigned peer = rank ^ (wrong_peer ? 3u : 2u), peer_block = block - rank + peer;
      auto* halves = static_cast<unsigned short*>(__cluster_map_shared_rank(smem + 1, peer));
      record.mapping_ok = __isClusterShared(halves) && !__isCtaShared(halves) && __cluster_query_shared_rank(halves) == peer;
      if (record.mapping_ok)
        for (unsigned h = 0; h < 2; ++h)
          record.old_value[h] = atomicCAS(halves + h, compare(rank, half_of(seed(peer_block, 1), h)), swap_value(block, h));
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0)
    for (unsigned w = 0; w < kWords; ++w) records[block].local[w] = smem[w];
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<Record> run(bool wrong_peer) {
  std::vector<Record> records(kGridBlocks);
  std::memset(records.data(), 0, records.size() * sizeof(Record));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kClusterBlocks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kGridBlocks), dim3(32), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  Record* d = nullptr;
  const size_t n = records.size() * sizeof(Record);
  require(cudaMalloc(&d, n), "allocate");
  require(cudaMemset(d, 0, n), "clear");
  require(cudaLaunchKernelEx(&cfg, cas16_kernel, d, wrong_peer), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(records.data(), d, n, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kClusterBlocks, region);
  if (cudaLaunchKernelEx(&cfg, cas16_kernel, records.data(), wrong_peer) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return records;
}

int check(bool wrong_peer, bool capture, unsigned& old_mismatches, unsigned& final_mismatches) {
  const std::vector<Record> records = run(wrong_peer);
  old_mismatches = final_mismatches = 0;
  for (unsigned block = 0; block < kGridBlocks; ++block) {
    const Record& r = records[block];
    if (capture) {
      std::printf("BLOCK %s %u %u %04x %04x", wrong_peer ? "wrong-peer" : "boundary", block, r.mapping_ok, r.old_value[0], r.old_value[1]);
      for (const auto w : r.local) std::printf(" %08x", w);
      std::putchar('\n');
    }
    if (!r.mapping_ok) {
      std::fprintf(stderr, "ERROR block %u: peer mapping failed\n", block);
      return 2;
    }
    const unsigned rank = block % kClusterBlocks, base = block - rank;
    const auto word1 = [&](unsigned caller_rank) {
      if (caller_rank) return seed(block, 1);  // both compares fail
      const unsigned caller = base + caller_rank;
      return uint32_t(swap_value(caller, 0)) | (uint32_t(swap_value(caller, 1)) << 16);
    };
    for (unsigned w = 0; w < kWords; ++w) {
      const uint32_t want = rank >= 2 && w == 1 ? word1((rank - 2) ^ unsigned(wrong_peer)) : seed(block, w);
      if (r.local[w] != want) {
        std::fprintf(stderr, "ERROR block %u: word %u is %08x, not %08x\n", block, w, r.local[w], want);
        return 2;
      }
      if (rank >= 2 && w == 1) final_mismatches += want != word1(rank - 2);
    }
    if (rank < 2) {
      const unsigned peer = base + (rank ^ (wrong_peer ? 3u : 2u)), intended = base + rank + 2;
      for (unsigned h = 0; h < 2; ++h) {
        if (r.old_value[h] != half_of(seed(peer, 1), h)) {
          std::fprintf(stderr, "ERROR block %u: returned half %u is %04x\n", block, h, r.old_value[h]);
          return 2;
        }
        old_mismatches += r.old_value[h] != half_of(seed(intended, 1), h);
      }
    }
  }
  return (old_mismatches || final_mismatches) ? 1 : 0;
}

}  // namespace

// --capture prints each block record.
int main(int argc, char** argv) {
  bool wrong_peer = false, capture = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer") == 0) wrong_peer = true;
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
  unsigned olds = 0, finals = 0;
  if (wrong_peer) {
    const int status = check(true, capture, olds, finals);
    if (status == 1) std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return status;
  }
  if (check(false, capture, olds, finals) != 0) {
    std::fprintf(stderr, "FAIL: %u old values and %u final words differ\n", olds, finals);
    return 1;
  }
  if (check(true, false, olds, finals) != 1 || olds != 8 || finals != 4) {
    std::fprintf(stderr, "FAIL wrong-peer control: %u old values and %u final words differ, wanted 8 and 4\n", olds, finals);
    return 1;
  }
  std::printf("cluster_dsmem_rank_remap_atomic_cas16: 8 returned halves, 2 swapped and 2 kept words of two halves, "
              "20 unchanged words; wrong-peer control rejected 8 old values and 4 final words\n");
  return 0;
}
