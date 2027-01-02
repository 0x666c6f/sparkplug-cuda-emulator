// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;

struct Record {
  Word before, destination, neighbor, after;
};
static_assert(sizeof(Record) == 16);

__global__ void store(Record* records, bool wrong_destination) {
  constexpr Word masks[] = {0x80000129u, 0x40000002u, 0x20000000u, 0x101u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  const Word value = block == 3 ? (lane == 0 ? 0xffffffffu : 1u) : lane + 1;
  auto& record = records[block];
  Word* destination = wrong_destination && block == 0
      ? &record.neighbor : &record.destination;
  cg::reduce_store_async(group, destination, value, cg::plus<Word>{});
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
  Record records[blocks];
  for (unsigned block = 0; block < blocks; ++block)
    records[block] = {0x13570000u + block, 7 + block, 0x24680000u + block, 0xabcd0000u + block};
#ifdef __CUDACC__
  Record* device;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  store<<<blocks, lanes>>>(device, argc == 2);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { store(records, argc == 2); });
#endif
  return std::fwrite(records, 1, sizeof records, stdout) == sizeof records && !std::fflush(stdout) ? 0 : 1;
}
