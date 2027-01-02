// SPDX-License-Identifier: Apache-2.0
// cuda::std::latch in a kernel: the same source for nvcc and for the emulator.
// latch IN OUT: IN has one seed word; OUT gets 4 words for each of 2 blocks x 256 threads.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/latch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>
namespace cs = cuda::std;
constexpr uint32_t kThreads = 256, kBlocks = 2;
struct Kernel { __device__ void operator()(uint32_t seed, cs::latch* latches, uint32_t* data, uint32_t* out) const {
  const uint32_t t = threadIdx.x, blk = blockIdx.x; cs::latch* first = latches + 3 * blk; uint32_t* d = data + kThreads * blk; uint32_t* o = out + 4 * (kThreads * blk + t);
  if (t == 0) { new (first) cs::latch(kThreads); new (first + 1) cs::latch(kThreads); new (first + 2) cs::latch(2 * kThreads); }
  __syncthreads();
  o[0] = first->try_wait();                 // nobody has counted down yet
  d[t] = seed ^ (t * 0x01000193u) ^ blk;
  first->count_down(); first->wait();       // then every word is written
  o[1] = d[(t * 37 + 11) % kThreads];
  first[1].arrive_and_wait();
  o[2] = first->try_wait();
#ifdef FAULT_ONE_STEP  // counts down by one where two are asked for: the latch never opens, so its try_wait stays false
  first[2].count_down(1); o[3] = first[2].try_wait();
#else
  first[2].count_down(2); first[2].wait(); o[3] = first[2].try_wait();
#endif
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t seed; cs::latch* latches; uint32_t *data, *out; const uint32_t words = 4 * kThreads * kBlocks; std::vector<uint32_t> h(words);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1 || cudaMalloc(&latches, sizeof(cs::latch) * 3 * kBlocks) || cudaMalloc(&data, kThreads * kBlocks * 4) || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, seed, latches, data, out); stream.sync();
  if (cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
