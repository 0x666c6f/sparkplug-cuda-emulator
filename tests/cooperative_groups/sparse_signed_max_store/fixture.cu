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
#include <cstddef>
#include <climits>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
using Value = int;
static_assert(sizeof(Value) == 4);
using Ref = cuda::atomic_ref<Value, cuda::thread_scope_device>;
constexpr std::size_t alignment = Ref::required_alignment;

constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
struct alignas(alignment) Record {
  Word before;
  alignas(alignment) Value value;
  Word alternate;
  Word after;
};
static_assert(sizeof(Record) == 16);
static_assert(offsetof(Record, value) % alignment == 0);

struct UnsignedMaximum {
  __device__ Value operator()(Value a, Value b) const {
    return static_cast<Word>(a) < static_cast<Word>(b) ? b : a;
  }
};

__global__ void store(Record* destinations, bool unsigned_order) {
  constexpr Word masks[] = {0x81008021u, 0x40001002u, 0x20000000u, 0x101u};
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Word mask = masks[block];
  if (!(mask & (Word{1} << lane))) return;
#ifdef __CUDACC__
  __syncwarp(mask);
#endif
  const auto group = cg::coalesced_threads();
  constexpr Value inputs[][5] = {
    {-15, -3, -3, INT_MIN, -6},
    {INT_MIN, INT_MAX, -1},
    {-23},
    {-8, 0},
  };
  const Value value = inputs[block][group.thread_rank()];
  auto& target = destinations[block].value;
  const Ref reference(target);
  if (unsigned_order)
    cg::reduce_store_async(group, reference, value, UnsignedMaximum{});
  else
    cg::reduce_store_async(group, reference, value, cg::greater<Value>{});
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
