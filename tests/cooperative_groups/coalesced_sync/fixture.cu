// SPDX-License-Identifier: Apache-2.0
// coalesced_group::sync between a write and a read of another member's word, over 64 lane masks, two rounds each.
#include <cooperative_groups.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned masks = 64, lanes = 32, words = 4;

__device__ unsigned mask_of(unsigned block) {
  // An odd multiplier walks every bit pattern class; lane 0 is always in, so no group is empty.
  unsigned m = (block * 0x9E3779B1u) ^ (block << 17) ^ (block * 0x85EBCA6Bu >> 7);
  return block == 0 ? ~0u : (m | 1u);
}

__global__ void sweep(unsigned* out, bool skip_sync) {
  __shared__ unsigned first[lanes], second[lanes];
  const unsigned block = blockIdx.x, lane = threadIdx.x;
  const unsigned mask = mask_of(block);
  unsigned* row = out + (block * lanes + lane) * words;
  if (!(mask & 1u << lane)) {
    row[0] = row[1] = row[2] = row[3] = 0xdeadbeefu;
    return;
  }
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  const unsigned rank = group.thread_rank(), size = group.size();
  // Each member reads the word of the member at the mirrored rank, whose lane it finds by counting the mask.
  auto lane_of = [&](unsigned r) {
    unsigned m = mask;
    while (r--) m &= m - 1;
    unsigned at = 0;
    while (!(m >> at & 1u)) ++at;
    return at;
  };
  first[lane] = 0x10000000u | block << 16 | lane << 8 | rank;
  if (!skip_sync) group.sync();
  row[0] = rank | size << 8;
  row[1] = first[lane_of(size - 1 - rank)];
  second[lane] = 0x20000000u | block << 16 | lane << 8 | (rank ^ 0x15u);
  if (!skip_sync) group.sync();
  row[2] = second[lane_of((rank + 1) % size)];
  group.sync();
  row[3] = group.num_threads();
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  // skip-sync: the CPU build alone, without the two syncs between the writes and the reads.
  const bool skip_sync = argc == 2 && !std::strcmp(argv[1], "skip-sync");
  if (argc > 2 || (argc == 2 && !skip_sync)) return 2;
  static unsigned out[masks * lanes * words];
#ifdef __CUDACC__
  if (skip_sync) return 2;
  unsigned* device;
  check(cudaMalloc(&device, sizeof out));
  sweep<<<masks, lanes>>>(device, false);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(masks, lanes, 0, [&] { sweep(out, skip_sync); });
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
