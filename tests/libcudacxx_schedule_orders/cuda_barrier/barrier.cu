// SPDX-License-Identifier: Apache-2.0
// cuda::barrier<cuda::thread_scope_block> in shared memory, with and without a completion function, in a kernel: the same source
// for nvcc and for the emulator. No word of the answers depends on the order of the threads.
// barrier IN OUT: IN has one seed word; OUT gets 256 words of each thread and 4 words of the block, for each of 3 blocks.
#include <cuda/barrier>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
constexpr uint32_t kThreads = 256, kBlocks = 3, kWords = kThreads + 4;

__host__ __device__ inline uint32_t mix(uint32_t seed, uint32_t i) {
  uint32_t x = (seed ^ i) * 0x9E3779B1u;
  x ^= x >> 15;
  return x * 0x85EBCA77u;
}

struct Completion {  // runs once per phase, after the last arrival and before anyone goes on
  uint32_t* phases;
  uint32_t* words;
  __device__ void operator()() noexcept {
#ifdef FAULT_NO_COMPLETION  // the completion forgets its phase: the phase count and the words of the next phase are wrong
    if (*phases == 1) return;
#endif
    *words ^= 0xC0FFEEu + *phases;
    ++*phases;
  }
};
using Plain = cuda::barrier<cuda::thread_scope_block>;
using Done = cuda::barrier<cuda::thread_scope_block, Completion>;

struct Kernel { __device__ void operator()(uint32_t seed, uint32_t* out) const {
  __shared__ Plain plain;
  __shared__ Done done;
  __shared__ uint32_t word[kThreads], phases, mixed;
  const uint32_t t = threadIdx.x, blk = blockIdx.x;
  if (t == 0) {
    phases = 0;
    mixed = seed;
    init(&plain, kThreads);
    init(&done, kThreads, Completion{&phases, &mixed});
  }
  __syncthreads();
  uint32_t acc = 0;
  for (uint32_t p = 0; p < 3; ++p) {  // each thread writes, waits, reads a neighbour, waits
    word[t] = mix(seed + p, blk * kThreads + t);
    plain.arrive_and_wait();
    acc = acc * 31 + word[(t + 1 + 17 * p) % kThreads];
    auto token = done.arrive();
    done.wait(cs::move(token));
    acc ^= mixed;  // what the completion of this phase left
  }
  // arrive(2) by the even threads of the upper half counts for the odd ones too, which only wait for the phase
  if (t >= kThreads / 2) {
    if (t % 2 == 0) plain.wait(plain.arrive(2));
    else plain.wait_parity(true);  // the phase after 3 that are done has parity 1
  } else {
    plain.arrive_and_wait();
  }
  // the upper half drops out: the next two phases wait for the lower half alone
  if (t >= kThreads / 2) {
    done.arrive_and_drop();
  } else {
    for (uint32_t p = 3; p < 5; ++p) {
      word[t] = mix(seed + p, t);
      done.arrive_and_wait();
      acc = acc * 7 + word[(t + 5 * p) % (kThreads / 2)] + mixed;
      done.arrive_and_wait();
    }
  }
  __syncthreads();
  uint32_t* o = out + kWords * blk;
  o[t] = acc;
  if (t == 0) { o[kThreads] = phases; o[kThreads + 1] = mixed; o[kThreads + 2] = Plain::max() >= kThreads && Done::max() >= kThreads; o[kThreads + 3] = 0x600Du; }
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  constexpr uint32_t words = kWords * kBlocks;
  uint32_t seed, *out;
  std::vector<uint32_t> h(words);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1 || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, seed, out);
  stream.sync();
  if (cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
