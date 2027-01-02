// SPDX-License-Identifier: Apache-2.0
// <cuda/std/ccomplex> in a kernel: +, -, *, unary -, ==, != of complex<float> and complex<double>, with a scalar too, conj and proj,
// for finite numbers: signed zeros, subnormals, and products up to 2^126. The same source for nvcc and for the emulator.
// ccomplex IN OUT: IN has 2,048 rows of 4 float words (two numbers z and w); OUT gets 25 words of 4 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/ccomplex>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
using cf = cs::complex<float>; using cd = cs::complex<double>;
static_assert(cs::is_same_v<cf::value_type, float> && sizeof(cd) == 16 && alignof(cf) == 8);
__device__ void put(uint32_t* o, cf z) { o[0] = cs::bit_cast<uint32_t>(z.real()); o[1] = cs::bit_cast<uint32_t>(z.imag()); }
__device__ void put(uint32_t* o, cd z) { const uint64_t a = cs::bit_cast<uint64_t>(z.real()), b = cs::bit_cast<uint64_t>(z.imag()); o[0] = uint32_t(a); o[1] = uint32_t(a >> 32); o[2] = uint32_t(b); o[3] = uint32_t(b >> 32); }
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint32_t* x = in + 4 * r; uint32_t* o = out + 25 * r;
  const float a = cs::bit_cast<float>(x[0]), b = cs::bit_cast<float>(x[1]), c = cs::bit_cast<float>(x[2]), d = cs::bit_cast<float>(x[3]);
  const cf z(a, b), w(c, d);
  put(o + 0, z + w); put(o + 2, z - w); put(o + 4, z * w);
#ifdef FAULT_CONJ  // the conjugate without the sign of a zero: 0 - b in place of -b
  put(o + 6, cf(a, 0.0f - b));
#else
  put(o + 6, cs::conj(z));
#endif
  put(o + 8, cs::proj(z)); put(o + 10, z * c); put(o + 12, c + z); put(o + 14, -z);
  o[16] = uint32_t(z == w) | uint32_t(z != w) << 1 | uint32_t(z == a) << 2 | uint32_t(cs::real(z) == a && cs::imag(z) == b) << 3;
  const cd zd(a, b), wd(c, d); put(o + 17, zd * wd); put(o + 21, zd + wd);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * 25);
  if (!from || !to || std::fread(h.data(), 4, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 16) || cudaMalloc(&out, kRows * 100) || cudaMemcpy(in, h.data(), kRows * 16, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 100)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 100, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * 25, to) != kRows * 25) return 1;
  return std::fclose(to);
}
