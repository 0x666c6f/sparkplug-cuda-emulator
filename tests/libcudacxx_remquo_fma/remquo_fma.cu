// SPDX-License-Identifier: Apache-2.0
// cuda::std::remquo, with its quotient, and cuda::std::fma of float in a kernel, against a GB10; on the host the same calls have the bits
// of the host's C library, as nvcc's host code has them, which a last word says. The same source for nvcc and for the emulator.
// remquo_fma IN OUT: IN has 8,192 rows of 3 float words (x, y, z); OUT gets 4 words of 4 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
__host__ __device__ inline void all(float x, float y, float z, uint32_t* o) {
  int q = 0x5A5A5A5A;
  o[0] = cs::bit_cast<uint32_t>(cs::remquo(x, y, &q)); o[1] = uint32_t(q);
#ifdef FAULT_PRODUCT  // the product rounded before the sum
  o[2] = cs::bit_cast<uint32_t>(x * y + z);
#else
  o[2] = cs::bit_cast<uint32_t>(cs::fma(x, y, z));
#endif
}
struct Kernel { __device__ void operator()(const float* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; all(in[3 * r], in[3 * r + 1], in[3 * r + 2], out + 4 * r);
} };
constexpr uint32_t kThreads = 256, kBlocks = 32, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; float* in; uint32_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  std::vector<float> x(kRows * 3); std::vector<uint32_t> h(kRows * 4);
  if (!from || !to || std::fread(x.data(), 4, kRows * 3, from) != kRows * 3 || cudaMalloc(&in, kRows * 12) || cudaMalloc(&out, kRows * 16) ||
      cudaMemcpy(in, x.data(), kRows * 12, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 16)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const float*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 16, cudaMemcpyDeviceToHost)) return 1;
  for (uint32_t r = 0; r < kRows; ++r) {  // the host: cuda::std's calls against the C library
    uint32_t v[3]; all(x[3 * r], x[3 * r + 1], x[3 * r + 2], v); int q = 0x5A5A5A5A; const float rem = ::remquof(x[3 * r], x[3 * r + 1], &q);
    const float f = ::fmaf(x[3 * r], x[3 * r + 1], x[3 * r + 2]);
    h[4 * r + 3] = v[0] == cs::bit_cast<uint32_t>(rem) && v[1] == uint32_t(q) && v[2] == cs::bit_cast<uint32_t>(f);
  }
  if (std::fwrite(h.data(), 4, kRows * 4, to) != kRows * 4) return 1;
  return std::fclose(to);
}
