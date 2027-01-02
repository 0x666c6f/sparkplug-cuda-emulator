// SPDX-License-Identifier: Apache-2.0
// cuda::std::counting_semaphore and binary_semaphore in a kernel: the same source for nvcc and for the emulator.
// semaphore IN OUT: IN has one seed word; OUT gets 4 words for each of 2 blocks, and 16 words of one thread's sequence for each block.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/atomic>
#include <cuda/std/semaphore>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>
namespace cs = cuda::std;
using S = cs::counting_semaphore<4>;
constexpr uint32_t kThreads = 256, kBlocks = 2;
static_assert(S::max() >= 4 && cs::binary_semaphore::max() >= 1);
struct Kernel { __device__ void operator()(uint32_t seed, S* sems, cs::binary_semaphore* bins, uint32_t* counters, uint32_t* out) const {
  const uint32_t t = threadIdx.x, blk = blockIdx.x; S* s = sems + blk; cs::binary_semaphore* bin = bins + blk; uint32_t* c = counters + 4 * blk;
  uint32_t* o = out + 4 * blk; uint32_t* q = out + 4 * kBlocks + 16 * blk;
  if (t == 0) { new (s) S(4); new (bin) cs::binary_semaphore(1); c[0] = c[1] = c[2] = c[3] = 0; }
  __syncthreads();
  cuda::atomic_ref<uint32_t, cuda::thread_scope_block> inside(c[0]), most(c[1]), done(c[2]), sum(c[3]);  // cuda:: for fetch_max
  s->acquire();                                  // at most 4 threads at once in here
  const uint32_t now = inside.fetch_add(1) + 1; most.fetch_max(now); sum.fetch_add(seed ^ t); inside.fetch_sub(1);
#ifdef FAULT_KEEP  // thread 0 keeps its count: one fewer is left at the end
  if (t != 0) s->release();
#else
  s->release();
#endif
  done.fetch_add(1);  // 256 threads of a block that take a binary_semaphore as a lock do not finish on a GB10: it is held by one thread below
  __syncthreads();
  if (t == 0) {
    o[0] = most.load() <= 4; o[1] = done.load(); o[2] = sum.load(); o[3] = inside.load();
    uint32_t n = 0; while (n < 8 && s->try_acquire()) ++n; q[0] = n;   // the counts that are left
    for (uint32_t i = 0; i < n; ++i) s->release();
    q[1] = bin->try_acquire(); q[2] = bin->try_acquire(); bin->release(); q[3] = bin->try_acquire(); bin->release();
    q[4] = s->try_acquire(); s->release(1); s->acquire(); q[5] = 1;  // never past 4: a release above max() is undefined
    for (uint32_t i = 6; i < 16; ++i) { const bool got = s->try_acquire(); q[i] = got; if (got && (seed >> i & 1)) s->release(); }
  }
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t seed; S* sems; cs::binary_semaphore* bins; uint32_t *counters, *out; const uint32_t words = 4 * kBlocks + 16 * kBlocks; std::vector<uint32_t> h(words);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1 || cudaMalloc(&sems, sizeof(S) * kBlocks) || cudaMalloc(&bins, sizeof(cs::binary_semaphore) * kBlocks) || cudaMalloc(&counters, 16 * kBlocks) || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, seed, sems, bins, counters, out); stream.sync();
  if (cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
