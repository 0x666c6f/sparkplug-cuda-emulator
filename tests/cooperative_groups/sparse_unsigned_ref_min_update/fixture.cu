// SPDX-License-Identifier: Apache-2.0
// libcu++ first: the emulator's gridDim and blockDim macros must not reach its runtime headers.
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
using Ref = cuda::atomic_ref<Word, cuda::thread_scope_device>;
constexpr std::size_t alignment = Ref::required_alignment;

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct alignas(alignment) Record {
  Word before;
  alignas(alignment) Word value;
  Word alternate;
  Word after;
};
static_assert(sizeof(Record) == 16);
static_assert(offsetof(Record, value) % alignment == 0);

struct SignedMinimum {
  __device__ Word operator()(Word a, Word b) const {
    // Flipping the sign bit maps signed order to unsigned order.
    return (a ^ 0x80000000u) < (b ^ 0x80000000u) ? a : b;
  }
};

__global__ void update(Record* destinations, bool signed_order) {
  constexpr Word masks[] = {0x81008021u, 0x40001002u, 0x20000000u, 0x101u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  constexpr Word inputs[][5] = {
    {0x80000001u, 0x7fffffffu, 42u, 0x90000000u, 41u},
    {0xf0000000u, 0x7ffffff1u, 0x7fffffffu},
    {0x80000006u},
    {0x80000000u, 17u},
  };
  const Word value = inputs[block][group.thread_rank()];
  auto& target = destinations[block].value;
  const Ref destination(target);
  if (signed_order)
    cg::reduce_update_async(group, destination, value, SignedMinimum{});
  else
    cg::reduce_update_async(group, destination, value, cg::less<Word>{});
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
  Record observed[] = {{0x53170000u, 0xf0000010u, 0x64280000u, 0xbcda0000u},
                       {0x53170001u, 0x7ffffff0u, 0x64280001u, 0xbcda0001u},
                       {0x53170002u, 0x90000007u, 0x64280002u, 0xbcda0002u},
                       {0x53170003u, 0x80000010u, 0x64280003u, 0xbcda0003u}};
#ifdef __CUDACC__
  Record* destinations;
  check(cudaMalloc(&destinations, sizeof observed));
  check(cudaMemcpy(destinations, observed, sizeof observed, cudaMemcpyHostToDevice));
  update<<<blocks, lanes>>>(destinations, argc == 2);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, destinations, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(destinations));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { update(observed, argc == 2); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
