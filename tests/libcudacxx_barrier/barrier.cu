// SPDX-License-Identifier: Apache-2.0
// cuda::std::barrier with a completion function, in a kernel: the same source for nvcc and for the emulator.
// barrier IN OUT: IN has one seed word; OUT gets 6 words for each of 2 blocks x 256 threads, and 2 words for each block.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/barrier>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <new>
#include <utility>
#include <vector>
namespace cs = cuda::std;
struct Done { uint32_t* phases; __device__ void operator()() noexcept {
#ifdef FAULT_COMPLETION  // the completion function counts twice
  *phases += 2;
#else
  *phases += 1;
#endif
} };
using B = cs::barrier<Done>;
constexpr uint32_t kThreads = 256, kBlocks = 2;
struct Kernel { __device__ void operator()(uint32_t seed, B* bars, uint32_t* data, uint32_t* phases, uint32_t* out) const {
  const uint32_t t = threadIdx.x, blk = blockIdx.x; B* bar = bars + blk; uint32_t* d = data + kThreads * blk; uint32_t* o = out + 6 * (kThreads * blk + t);
  if (t == 0) { phases[blk] = 0; new (bar) B(kThreads, Done{phases + blk}); }
  __syncthreads();
  for (uint32_t p = 0; p < 3; ++p) {
    d[t] = seed * (p + 1) + t * 7 + blk;
    bar->arrive_and_wait();
    o[p] = d[(t + 1 + p) % kThreads] ^ (phases[blk] << 24);  // a neighbour's word and the number of finished phases
    bar->arrive_and_wait();
  }
  auto token = bar->arrive(); d[t] = t; bar->wait(cs::move(token)); o[3] = phases[blk];
  o[4] = d[kThreads - 1 - t];
  bar->arrive_and_wait();
  if (t >= kThreads / 2) { bar->arrive_and_drop(); return; }  // half leave: the next phase waits for the others alone
  bar->arrive_and_wait(); o[5] = phases[blk];
  if (t == 0) { out[6 * kThreads * kBlocks + 2 * blk] = phases[blk]; out[6 * kThreads * kBlocks + 2 * blk + 1] = uint32_t(B::max() > kThreads); }
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t seed; B* bars; uint32_t *data, *phases, *out; const uint32_t words = 6 * kThreads * kBlocks + 2 * kBlocks; std::vector<uint32_t> h(words);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1 || cudaMalloc(&bars, sizeof(B) * kBlocks) || cudaMalloc(&data, kThreads * kBlocks * 4) || cudaMalloc(&phases, kBlocks * 4) || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, seed, bars, data, phases, out); stream.sync();
  if (cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
