// SPDX-License-Identifier: Apache-2.0
// The functions of <cuda/std/complex> for complex<float> in a kernel, against a GB10: abs, arg, exp, log, log10, sqrt, pow with a real number
// on either side, polar, sin, cos, sinh, cosh, and exp(w) * z. Finite, nonzero numbers, so that no float
// operator gives a NaN. The same source for nvcc and for the emulator.
// complex_functions IN OUT: IN has 4,096 rows of 4 float words (z and w); OUT gets 26 words of 4 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/complex>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; using cf = cs::complex<float>;
__device__ uint32_t bits(float x) { return cs::bit_cast<uint32_t>(x); }
__device__ void put(uint32_t* o, cf z) { o[0] = bits(z.real()); o[1] = bits(z.imag()); }
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint32_t* x = in + 4 * r; uint32_t* o = out + 26 * r;
  const cf z(cs::bit_cast<float>(x[0]), cs::bit_cast<float>(x[1])), w(cs::bit_cast<float>(x[2]), cs::bit_cast<float>(x[3]));
  o[0] = bits(cs::abs(z)); o[1] = bits(cs::arg(z));
  put(o + 2, cs::exp(z)); put(o + 4, cs::log(z)); put(o + 6, cs::log10(z)); put(o + 8, cs::sqrt(z));
  put(o + 10, cs::pow(z, w.real())); put(o + 12, cs::pow(w.real(), z));
#ifdef FAULT_HOST  // polar from the sine and cosine of the C library, as the emulator had them before libcu++'s builtins went to device_math.h
  put(o + 14, cf(cs::fabs(z.real()) * ::cosf(z.imag()), cs::fabs(z.real()) * ::sinf(z.imag())));
#else
  put(o + 14, cs::polar(cs::fabs(z.real()), z.imag()));
#endif
  put(o + 16, cs::sin(z)); put(o + 18, cs::cos(z)); put(o + 20, cs::sinh(z)); put(o + 22, cs::cosh(z)); put(o + 24, cs::exp(w) * z);
} };
constexpr uint32_t kThreads = 256, kBlocks = 16, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * 26);
  if (!from || !to || std::fread(h.data(), 4, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 16) || cudaMalloc(&out, kRows * 104) || cudaMemcpy(in, h.data(), kRows * 16, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 104)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 104, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * 26, to) != kRows * 26) return 1;
  return std::fclose(to);
}
