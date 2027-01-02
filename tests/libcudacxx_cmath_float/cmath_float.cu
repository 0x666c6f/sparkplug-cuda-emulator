// SPDX-License-Identifier: Apache-2.0
// The FP32 functions of <cuda/std/cmath> in a kernel, and cuda::sincos, against a GB10: sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
// asinh, acosh, atanh, exp, exp2, log, log10, log2, log1p, cbrt, erfc, tgamma, lgamma, atan2, pow and hypot. On the host the same calls
// have the host's bits, as nvcc's host code has them: a last word says whether every one of them is that of the C library.
// The same source for nvcc and for the emulator.
// cmath_float IN OUT: IN has 8,192 rows of 2 float words (x, y); OUT gets 28 words of 4 bytes for each row.
#include <cuda/__cmath/sincos.h>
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
constexpr int F = 27;
__host__ __device__ inline void all(float x, float y, float* v) {
  v[0] = cs::sin(x); v[1] = cs::cos(x); v[2] = cs::tan(x); v[3] = cs::asin(x); v[4] = cs::acos(x); v[5] = cs::atan(x);
  v[6] = cs::sinh(x); v[7] = cs::cosh(x); v[8] = cs::tanh(x); v[9] = cs::asinh(x); v[10] = cs::acosh(x); v[11] = cs::atanh(x);
  v[12] = cs::exp(x); v[13] = cs::exp2(x); v[14] = cs::log(x); v[15] = cs::log10(x); v[16] = cs::log2(x); v[17] = cs::log1p(x); v[18] = cs::cbrt(x);
  v[19] = cs::erfc(x); v[20] = cs::tgamma(x); v[21] = cs::lgamma(x); v[22] = cs::atan2(x, y); v[23] = cs::pow(x, y); v[24] = cs::hypot(x, y);
  const auto sc = cuda::sincos(x); v[25] = sc.sin; v[26] = sc.cos;
}
struct Kernel { __device__ void operator()(const float* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; float v[F]; all(in[2 * r], in[2 * r + 1], v);
#ifdef FAULT_SWAP  // log2 and log10 the other way round
  const float t = v[15]; v[15] = v[16]; v[16] = t;
#endif
  for (int j = 0; j < F; ++j) out[28 * r + j] = cs::bit_cast<uint32_t>(v[j]);
} };
// The host's C library, for the last word
static bool host_bits(float x, float y, const float* v) {
  float s, c; ::sincosf(x, &s, &c);
  const float w[F] = {::sinf(x), ::cosf(x), ::tanf(x), ::asinf(x), ::acosf(x), ::atanf(x), ::sinhf(x), ::coshf(x), ::tanhf(x), ::asinhf(x), ::acoshf(x), ::atanhf(x),
                      ::expf(x), ::exp2f(x), ::logf(x), ::log10f(x), ::log2f(x), ::log1pf(x), ::cbrtf(x), ::erfcf(x), ::tgammaf(x), ::lgammaf(x), ::atan2f(x, y), ::powf(x, y), ::hypotf(x, y), s, c};
  for (int j = 0; j < F; ++j) if (cs::bit_cast<uint32_t>(v[j]) != cs::bit_cast<uint32_t>(w[j])) return false;
  return true;
}
constexpr uint32_t kThreads = 256, kBlocks = 32, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; float* in; uint32_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<float> x(kRows * 2); std::vector<uint32_t> h(kRows * 28);
  if (!from || !to || std::fread(x.data(), 4, kRows * 2, from) != kRows * 2 || cudaMalloc(&in, kRows * 8) || cudaMalloc(&out, kRows * 112) || cudaMemcpy(in, x.data(), kRows * 8, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 112)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const float*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 112, cudaMemcpyDeviceToHost)) return 1;
  for (uint32_t r = 0; r < kRows; ++r) { float v[F]; all(x[2 * r], x[2 * r + 1], v); h[28 * r + 27] = host_bits(x[2 * r], x[2 * r + 1], v); }
  if (std::fwrite(h.data(), 4, kRows * 28, to) != kRows * 28) return 1;
  return std::fclose(to);
}
