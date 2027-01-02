// SPDX-License-Identifier: Apache-2.0
// libcu++ first: the emulator's gridDim and blockDim macros must not reach its runtime headers.
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
using Atomic = cuda::atomic<Word, cuda::thread_scope_device>;

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct Record {
  Word before, value, alternate, after;
};
static_assert(sizeof(Record) == 16);

struct Destination {
  Word before;
  Atomic value;
  Atomic alternate;
  Word after;

#ifdef __CUDACC__
  __device__
#endif
  Destination(Word left, Word seed, Word other, Word right)
      : before(left), value(seed), alternate(other), after(right) {}
};

__global__ void store(Destination* destinations, bool wrong_destination) {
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
  auto& record = destinations[block];
  auto& target = wrong_destination && block == 0 ? record.alternate : record.value;
  cg::reduce_store_async(group, target, value, cg::bit_xor<Word>{});
  group.sync();
}

#ifdef __CUDACC__
__global__ void initialize(Destination* destinations) {
  const unsigned slot = threadIdx.x;
  new (&destinations[slot]) Destination{0x13570000u + slot, 7 + slot,
                                       0x24680000u + slot, 0xabcd0000u + slot};
}

__global__ void observe(const Destination* destinations, Record* output) {
  const unsigned slot = threadIdx.x;
  const auto& record = destinations[slot];
  output[slot] = {record.before, record.value.load(cuda::memory_order_relaxed),
                  record.alternate.load(cuda::memory_order_relaxed), record.after};
}

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char**) {
  if (argc > 2) return 2;
  Record observed[blocks];
#ifdef __CUDACC__
  Destination* destinations;
  Record* output;
  check(cudaMalloc(&destinations, blocks * sizeof(Destination)));
  check(cudaMalloc(&output, sizeof observed));
  initialize<<<1, blocks>>>(destinations);
  check(cudaGetLastError());
  store<<<blocks, lanes>>>(destinations, argc == 2);
  check(cudaGetLastError());
  observe<<<1, blocks>>>(destinations, output);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, output, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(output));
  check(cudaFree(destinations));
#else
  Destination destinations[] = {{0x13570000u, 7, 0x24680000u, 0xabcd0000u},
                                {0x13570001u, 8, 0x24680001u, 0xabcd0001u},
                                {0x13570002u, 9, 0x24680002u, 0xabcd0002u},
                                {0x13570003u, 10, 0x24680003u, 0xabcd0003u}};
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { store(destinations, argc == 2); });
  for (unsigned slot = 0; slot < blocks; ++slot) {
    const auto& record = destinations[slot];
    observed[slot] = {record.before, record.value, record.alternate, record.after};
  }
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
