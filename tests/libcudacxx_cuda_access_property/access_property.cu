// SPDX-License-Identifier: Apache-2.0
// <cuda/access_property>: the 64-bit L2 policy of every constructor of cuda::access_property, in a kernel (libcu++ uses createpolicy there)
// and on the host (libcu++'s own formula), for fractions, address ranges and the four static properties. The same source for nvcc and for
// the emulator. The addresses are only encoded, never accessed.
// access_property IN OUT: IN has 2,048 rows of 3 words (an address; the primary and total sizes; the bits of a fraction); OUT gets
// 2 x 17 words of 8 bytes for each row: those of the kernel, then those of the host.
#include <cuda/access_property>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; using ap = cuda::access_property;
static_assert(sizeof(ap) == 8 && cs::is_trivially_copyable_v<ap>);
__host__ __device__ inline void policies(const uint64_t* x, uint64_t* o) {
  void* p = reinterpret_cast<void*>(x[0]); const size_t primary = uint32_t(x[1]), total = uint32_t(x[1] >> 32);
  const float f = cs::bit_cast<float>(uint32_t(x[2]));
  o[0] = uint64_t(ap(ap::normal{}, f)); o[1] = uint64_t(ap(ap::streaming{}, f)); o[2] = uint64_t(ap(ap::persisting{}, f));
  o[3] = uint64_t(ap(ap::normal{}, f, ap::streaming{})); o[4] = uint64_t(ap(ap::persisting{}, f, ap::streaming{}));
  o[5] = uint64_t(ap(p, primary, total, ap::normal{})); o[6] = uint64_t(ap(p, primary, total, ap::streaming{}));
#ifdef FAULT_KIND  // a streaming range where a persisting one is asked for
  o[7] = uint64_t(ap(p, primary, total, ap::streaming{}));
#else
  o[7] = uint64_t(ap(p, primary, total, ap::persisting{}));
#endif
  o[8] = uint64_t(ap(p, primary, total, ap::global{}, ap::streaming{})); o[9] = uint64_t(ap(p, primary, total, ap::normal{}, ap::streaming{}));
  o[10] = uint64_t(ap(p, primary, total, ap::streaming{}, ap::streaming{})); o[11] = uint64_t(ap(p, primary, total, ap::persisting{}, ap::streaming{}));
  o[12] = uint64_t(ap(ap::global{})); o[13] = uint64_t(ap(ap::normal{})); o[14] = uint64_t(ap(ap::streaming{})); o[15] = uint64_t(ap(ap::persisting{}));
  o[16] = uint64_t(ap{});
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; policies(in + 3 * r, out + 34 * r);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> x(kRows * 3), h(kRows * 34);
  if (!from || !to || std::fread(x.data(), 8, kRows * 3, from) != kRows * 3 || cudaMalloc(&in, kRows * 24) || cudaMalloc(&out, kRows * 272) || cudaMemcpy(in, x.data(), kRows * 24, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 272)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 272, cudaMemcpyDeviceToHost)) return 1;
  for (uint32_t r = 0; r < kRows; ++r) policies(x.data() + 3 * r, h.data() + 34 * r + 17);
  if (std::fwrite(h.data(), 8, kRows * 34, to) != kRows * 34) return 1;
  return std::fclose(to);
}
