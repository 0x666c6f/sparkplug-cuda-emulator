// SPDX-License-Identifier: Apache-2.0
// The control of the schedule orders: each block draws a ticket of the device with cuda::atomic_ref, and the first lane of each warp
// a ticket of its block. Which block and which warp get which ticket depends on the order they run in, on a GB10 as in the emulator.
// ticket IN OUT: IN has one word that is not read; OUT gets 8 tickets of the blocks, then 4 tickets of the warps of each block.
#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
constexpr uint32_t kThreads = 128, kBlocks = 8, kWarps = kThreads / 32, kWords = kBlocks + kBlocks * kWarps;

struct Kernel { __device__ void operator()(uint32_t* next, uint32_t* out) const {
  __shared__ uint32_t warps;
  const uint32_t t = threadIdx.x, blk = blockIdx.x;
  if (t == 0) {
    warps = 0;
    out[blk] = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*next).fetch_add(1);
  }
  __syncthreads();
  if (t % 32 == 0) out[kBlocks + blk * kWarps + t / 32] = cuda::atomic_ref<uint32_t, cuda::thread_scope_block>(warps).fetch_add(1);
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  uint32_t *next, *out;
  std::vector<uint32_t> h(kWords);
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || cudaMalloc(&next, 4) || cudaMemset(next, 0, 4) || cudaMalloc(&out, kWords * 4) || cudaMemset(out, 0xC3, kWords * 4)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, next, out);
  stream.sync();
  if (cudaMemcpy(h.data(), out, kWords * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kWords, to) != kWords) return 1;
  return std::fclose(to);
}
