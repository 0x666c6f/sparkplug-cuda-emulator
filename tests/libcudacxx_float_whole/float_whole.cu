// SPDX-License-Identifier: Apache-2.0
// lrint, llrint, lround and llround of float in <cuda/std/cmath>, in a kernel against a GB10, past the ends of long long and at NaNs too.
// On the host the same calls have the host's answers, as nvcc's host code has them: a last word says whether each is that of the C library.
// The same source for nvcc and for the emulator. float_whole IN OUT: IN has 8,192 floats; OUT gets 5 words of 8 bytes for each.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
constexpr uint32_t kThreads = 256, kBlocks = 32, kRows = kThreads * kBlocks, K = 5;
__host__ __device__ inline void all(float x, uint64_t* v) {
  v[0] = uint64_t(cs::lrint(x)); v[1] = uint64_t(cs::llrint(x)); v[2] = uint64_t(cs::lround(x)); v[3] = uint64_t(cs::llround(x));
#ifdef FAULT_TRUNC  // llround toward zero: every half and more is one off
  v[3] = uint64_t((long long)cs::trunc(x));
#endif
}
struct Kernel { __device__ void operator()(const float* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; all(in[r], out + K * r);
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; float* in; uint64_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  std::vector<float> x(kRows); std::vector<uint64_t> h(kRows * K);
  if (!from || !to || std::fread(x.data(), 4, kRows, from) != kRows || cudaMalloc(&in, kRows * 4) || cudaMalloc(&out, kRows * K * 8) ||
      cudaMemcpy(in, x.data(), kRows * 4, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * K * 8)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const float*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * K * 8, cudaMemcpyDeviceToHost)) return 1;
  for (uint32_t r = 0; r < kRows; ++r) {
    uint64_t v[K]; all(x[r], v);
    h[K * r + 4] = v[0] == uint64_t(::lrintf(x[r])) && v[1] == uint64_t(::llrintf(x[r])) && v[2] == uint64_t(::lroundf(x[r])) && v[3] == uint64_t(::llroundf(x[r]));
  }
  if (std::fwrite(h.data(), 8, kRows * K, to) != kRows * K) return 1;
  return std::fclose(to);
}
