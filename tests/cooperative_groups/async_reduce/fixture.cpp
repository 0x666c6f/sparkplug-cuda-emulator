// SPDX-License-Identifier: Apache-2.0
// libcu++ first: the emulator's gridDim and blockDim macros must not reach its runtime headers.
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 4;
constexpr unsigned width = 32;

struct alignas(16) Record {
  unsigned before, store, update, after;
};
static_assert(sizeof(unsigned) == 4 && sizeof(Record) == 16);
using Ref = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
static_assert(alignof(Record) % Ref::required_alignment == 0);
static_assert(offsetof(Record, store) % Ref::required_alignment == 0);
static_assert(offsetof(Record, update) % Ref::required_alignment == 0);

__global__ void sweep(Record* words, Record* observed, bool missed_update) {
  const auto group = cg::tiled_partition<width>(cg::this_thread_block());
  const unsigned block = blockIdx.x;
  const unsigned lane = group.thread_rank();
  const unsigned value = lane + 1;
  auto& record = words[block];
  const Ref store(record.store), update(record.update);
  cg::reduce_store_async(group, store, value, cg::plus<unsigned>{});
  group.sync();
  const unsigned stored = store.load(cuda::memory_order_relaxed);

  // The control skips block 0's update; CUDA always runs it.
  if (!(missed_update && block == 0)) cg::reduce_update_async(group, update, value, cg::plus<unsigned>{});
  group.sync();
  const unsigned updated = update.load(cuda::memory_order_relaxed);
  if (lane == 0) observed[block] = {record.before, stored, updated, record.after};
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
  Record words[blocks], observed[blocks]{};
  for (unsigned block = 0; block < blocks; ++block)
    words[block] = {0x1234b000u + block, 7, 7, 0xabcd0000u + block};
#ifdef __CUDACC__
  if (argc != 1) return 2;
  Record *device_words, *device_observed;
  check(cudaMalloc(&device_words, sizeof words));
  check(cudaMalloc(&device_observed, sizeof observed));
  check(cudaMemcpy(device_words, words, sizeof words, cudaMemcpyHostToDevice));
  sweep<<<blocks, width>>>(device_words, device_observed, false);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, device_observed, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(device_observed));
  check(cudaFree(device_words));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, width, 0, [&] { sweep(words, observed, argc > 1); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
