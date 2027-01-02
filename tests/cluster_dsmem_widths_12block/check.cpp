// SPDX-License-Identifier: Apache-2.0
// Stores and loads of every width on other blocks' shared memory through __cluster_map_shared_rank in 2 clusters of
// 12 blocks. Rank r owns 16 bytes in the inbox of rank (r + 5) mod 12 and stores into it, byte for byte apart:
// a uint8_t at byte 1, a uint16_t at bytes 2-3, a uint32_t at 4-7, a uint64_t at 8-15; byte 0 stays. It also stores a
// uint4 into a second inbox, and loads a uint4 and a double2 from rank (r + 7) mod 12. Every block records its 96
// words of shared memory and what it loaded. The control maps to (r + 6) and (r + 8) mod 12 instead.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ENABLE_VECTORS
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <vector_functions.h>
#include <vector_types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kRanks = 12;
constexpr unsigned kBlocks = 2 * kRanks;
constexpr unsigned kWords = 96;           // words 0..47: 12 slots of 16 bytes; 48..95: 12 uint4 slots
constexpr unsigned kRecord = kWords + 8;  // the words, the loaded uint4, the loaded double2 as 4 words

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t seed(unsigned block, unsigned word) { return 0xA5000000u | (block << 12) | word; }
__host__ __device__ uint32_t tag(unsigned block, unsigned k) { return 0x3C000000u | (block << 16) | (k * 0x1111u); }

KERNEL void widths_kernel(uint32_t* out, bool wrong) {
  const unsigned block = blockIdx.x, rank = __clusterRelativeBlockRank();
  if (threadIdx.x < kWords) smem[threadIdx.x] = seed(block, threadIdx.x);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    const unsigned to = (rank + (wrong ? 6 : 5)) % kRanks, from = (rank + (wrong ? 8 : 7)) % kRanks;
    auto* inbox = static_cast<unsigned char*>(__cluster_map_shared_rank(smem, to)) + 16 * rank;
    *(inbox + 1) = static_cast<uint8_t>(tag(block, 1));
    *reinterpret_cast<uint16_t*>(inbox + 2) = static_cast<uint16_t>(tag(block, 2));
    *reinterpret_cast<uint32_t*>(inbox + 4) = tag(block, 3);
    *reinterpret_cast<uint64_t*>(inbox + 8) = (uint64_t(tag(block, 5)) << 32) | tag(block, 4);
    auto* wide = static_cast<uint4*>(__cluster_map_shared_rank(smem + 48, to)) + rank;
    *wide = make_uint4(tag(block, 6), tag(block, 7), tag(block, 8), tag(block, 9));
    const auto* src = static_cast<const uint4*>(__cluster_map_shared_rank(smem + 48, from));
    const uint4 got = src[rank];
    const double2 d = *reinterpret_cast<const double2*>(src + (rank + 1) % kRanks);
    uint32_t* r = out + block * kRecord + kWords;
    r[0] = got.x, r[1] = got.y, r[2] = got.z, r[3] = got.w;
    memcpy(r + 4, &d, sizeof d);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x < kWords) out[block * kRecord + threadIdx.x] = smem[threadIdx.x];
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
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(128), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaFuncSetAttribute(widths_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, widths_kernel, d, wrong), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(widths_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, widths_kernel, out.data(), wrong) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

// The record of `block` when stores go to (r + s) and loads come from (r + l).
std::vector<uint32_t> expected(unsigned block, unsigned s, unsigned l) {
  std::vector<uint32_t> w(kRecord);
  const unsigned rank = block % kRanks, base = block - rank;
  for (unsigned i = 0; i < kWords; ++i) w[i] = seed(block, i);
  const unsigned sender_rank = (rank + kRanks - s) % kRanks, sender = base + sender_rank;
  uint32_t* slot = w.data() + 4 * sender_rank;
  slot[0] = (slot[0] & 0xFFFF00FFu) | ((tag(sender, 1) & 0xFFu) << 8);
  slot[0] = (slot[0] & 0x0000FFFFu) | (tag(sender, 2) << 16);
  slot[1] = tag(sender, 3), slot[2] = tag(sender, 4), slot[3] = tag(sender, 5);
  uint32_t* wide = w.data() + 48 + 4 * sender_rank;
  for (unsigned k = 0; k < 4; ++k) wide[k] = tag(sender, 6 + k);
  // Loads from `from`: its uint4 slot `rank`, which its sender (from - s) filled, and slot rank + 1.
  const unsigned from_rank = (rank + l) % kRanks, from = base + from_rank;
  const auto slot_of = [&](unsigned owner_rank, unsigned slot_index, unsigned k) {
    const unsigned owner = base + owner_rank, filler_rank = (owner_rank + kRanks - s) % kRanks;
    return slot_index == filler_rank ? tag(base + filler_rank, 6 + k) : seed(owner, 48 + 4 * slot_index + k);
  };
  (void)from;
  for (unsigned k = 0; k < 4; ++k) w[kWords + k] = slot_of(from_rank, rank, k);
  for (unsigned k = 0; k < 4; ++k) w[kWords + 4 + k] = slot_of(from_rank, (rank + 1) % kRanks, k);
  return w;
}

}  // namespace

// --capture prints each block's record; --wrong-peer maps to the other peers.
int main(int argc, char** argv) {
  bool capture = false, wrong = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong && std::strcmp(argv[i], "--wrong-peer") == 0) wrong = true;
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
      std::printf("BLOCK %s %u", wrong ? "wrong-peer" : "boundary", block);
      for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", r[i]);
      std::putchar('\n');
    }
    const std::vector<uint32_t> want = expected(block, wrong ? 6 : 5, wrong ? 8 : 7), meant = expected(block, 5, 7);
    for (unsigned i = 0; i < kRecord; ++i) {
      if (r[i] != want[i]) {
        std::fprintf(stderr, "ERROR block %u word %u is %08x, not %08x\n", block, i, r[i], want[i]);
        return 2;
      }
      differ += r[i] != meant[i];
    }
  }
  if (wrong) {
    std::fprintf(stderr, "FAIL: %u words differ from the intended peers\n", differ);
    return differ ? 1 : 2;
  }
  std::printf("cluster_dsmem_widths_12block: 1-, 2-, 4-, 8- and 16-byte stores and 16-byte loads on peers, 24 blocks, "
              "%u words\n", kBlocks * kRecord);
  return 0;
}
