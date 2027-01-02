// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
static_assert(sizeof(int) == 4);
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct Record {
  Word before;
  int value;
  Word alternate;
  Word after;
};
static_assert(sizeof(Record) == 16);

struct UnsignedMaximum {
  __device__ int operator()(int a, int b) const {
    return static_cast<Word>(a) > static_cast<Word>(b) ? a : b;
  }
};

__global__ void store(Record* destinations, bool unsigned_order) {
  constexpr Word masks[] = {0x42004081u, 0x20000808u, 0x00010000u, 0x10000020u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  constexpr int inputs[][5] = {
    {-9, INT_MAX, -1, 12, INT_MIN},
    {-8, 0, -12},
    {-29},
    {-3, 19},
  };
  const int value = inputs[block][group.thread_rank()];
  int* destination = &destinations[block].value;
  if (unsigned_order)
    cg::reduce_store_async(group, destination, value, UnsignedMaximum{});
  else
    cg::reduce_store_async(group, destination, value, cg::greater<int>{});
  group.sync();
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char**) {
  if (argc > 2) return 2;
  Record observed[] = {{0x53170000u, 11, 0x64280000u, 0xbcda0000u},
                       {0x53170001u, 12, 0x64280001u, 0xbcda0001u},
                       {0x53170002u, 13, 0x64280002u, 0xbcda0002u},
                       {0x53170003u, 14, 0x64280003u, 0xbcda0003u}};
#ifdef __CUDACC__
  Record* destinations;
  check(cudaMalloc(&destinations, sizeof observed));
  check(cudaMemcpy(destinations, observed, sizeof observed, cudaMemcpyHostToDevice));
  store<<<blocks, lanes>>>(destinations, argc == 2);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, destinations, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(destinations));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { store(observed, argc == 2); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
