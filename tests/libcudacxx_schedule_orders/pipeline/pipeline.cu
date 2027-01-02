// SPDX-License-Identifier: Apache-2.0
// cuda::pipeline in a kernel, the same source for nvcc and for the emulator: a block pipeline of 2 stages whose producer and
// consumer warps are apart, and a pipeline of each thread, with cuda::memcpy_async. No word of the answers depends on the order
// of the threads. pipeline IN OUT: IN has one seed word; OUT gets 128 words of the consumers and 256 words of the threads, for each
// of 2 blocks.
#include <cooperative_groups.h>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/pipeline>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cg = cooperative_groups;
constexpr uint32_t kThreads = 256, kHalf = 128, kBlocks = 2, kStages = 2, kChunks = 8, kChunkWords = kHalf * 4;
constexpr uint32_t kOwn = 4, kOwnWords = 2;  // the pipeline of each thread: 4 copies of 2 words
constexpr uint32_t kData = kBlocks * kChunks * kChunkWords, kOwnData = kBlocks * kThreads * kOwn * kOwnWords, kWords = kHalf + kThreads;

uint32_t mix(uint32_t seed, uint32_t i) {
  uint32_t x = (seed ^ i) * 0x9E3779B1u;
  x ^= x >> 16;
  return x * 0x7FEB352Du;
}

struct Kernel { __device__ void operator()(const uint32_t* data, const uint32_t* own, uint32_t* out) const {
  __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, kStages> state;
  alignas(16) __shared__ uint32_t stage[kStages][kChunkWords];
  alignas(8) __shared__ uint32_t mine[kThreads][kOwn][kOwnWords];
  const uint32_t t = threadIdx.x, blk = blockIdx.x;
  const auto block = cg::this_thread_block();
  const bool producer = t < kHalf;  // warps 0 to 3 copy, warps 4 to 7 read
  auto pipe = cuda::make_pipeline(block, &state, producer ? cuda::pipeline_role::producer : cuda::pipeline_role::consumer);
  const uint32_t* from = data + blk * kChunks * kChunkWords;
  uint32_t acc = 0;
  for (uint32_t c = 0; c < kChunks; ++c) {
    const uint32_t s = c % kStages;
    if (producer) {
      pipe.producer_acquire();
      cuda::memcpy_async(&stage[s][4 * t], from + c * kChunkWords + 4 * t, cuda::aligned_size_t<16>(16), pipe);
      pipe.producer_commit();
    } else {
      pipe.consumer_wait();
#ifdef FAULT_STAGE  // the consumers read the other stage: the chunk before, or none yet
      const uint32_t* w = stage[s ^ 1] + 4 * (t - kHalf);
#else
      const uint32_t* w = stage[s] + 4 * (t - kHalf);
#endif
      acc = acc * 3 + (w[0] ^ w[1]) + (w[2] << 1) - w[3];
      pipe.consumer_release();
    }
  }
  if (!producer) out[blk * kWords + (t - kHalf)] = acc;
  // the pipeline of each thread: all copies first, then wait for them one at a time from the oldest
  auto own_pipe = cuda::make_pipeline();
  const uint32_t* src = own + (blk * kThreads + t) * kOwn * kOwnWords;
  for (uint32_t i = 0; i < kOwn; ++i) {
    own_pipe.producer_acquire();
    cuda::memcpy_async(mine[t][i], src + i * kOwnWords, cuda::aligned_size_t<8>(8), own_pipe);
    own_pipe.producer_commit();
  }
  uint32_t sum = 0;
  cuda::pipeline_consumer_wait_prior<kOwn - 1>(own_pipe);  // the first copy is in
  sum = mine[t][0][0] * 5 + mine[t][0][1];
  own_pipe.consumer_release();
  for (uint32_t i = 1; i < kOwn; ++i) {
    own_pipe.consumer_wait();
    sum = sum * 5 + (mine[t][i][0] ^ (mine[t][i][1] >> i));
    own_pipe.consumer_release();
  }
  out[blk * kWords + kHalf + t] = sum;
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  constexpr uint32_t words = kWords * kBlocks;
  uint32_t seed, *data, *own, *out;
  std::vector<uint32_t> h(words), hd(kData), ho(kOwnData);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || std::fread(&seed, 4, 1, from) != 1) return 1;
  for (uint32_t i = 0; i < kData; ++i) hd[i] = mix(seed, i);
  for (uint32_t i = 0; i < kOwnData; ++i) ho[i] = mix(~seed, i);
  if (cudaMalloc(&data, kData * 4) || cudaMalloc(&own, kOwnData * 4) || cudaMalloc(&out, words * 4) || cudaMemset(out, 0xC3, words * 4) ||
      cudaMemcpy(data, hd.data(), kData * 4, cudaMemcpyHostToDevice) || cudaMemcpy(own, ho.data(), kOwnData * 4, cudaMemcpyHostToDevice)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, data, own, out);
  stream.sync();
  if (cudaMemcpy(h.data(), out, words * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, words, to) != words) return 1;
  return std::fclose(to);
}
