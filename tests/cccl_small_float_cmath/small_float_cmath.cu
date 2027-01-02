// SPDX-License-Identifier: Apache-2.0
// <cuda/std/cmath> and <cuda/std/bit> of CUDA's small floating-point types in a kernel, over every bit pattern: __half and __nv_bfloat16
// (65,536 each), __nv_fp8_e4m3, __nv_fp8_e5m2 and __nv_fp8_e8m0 (256 each). The same source for nvcc and for the emulator.
// small_float_cmath IN OUT: IN is not read; OUT gets one word of 8 bytes for each pattern, type after type in that order.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;

template <class T> struct Word { using type = cs::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>; };
template <class T> __device__ uint64_t code(T v) { return uint64_t(cs::bit_cast<typename Word<T>::type>(v)); }
// One pattern: bits 0-15 the pattern again, 16-24 isnan, isinf, isfinite, isnormal, signbit and fpclassify, 25-40 fabs, 41-56 copysign with -0.
template <class T> struct Kernel { __device__ void operator()(uint64_t* out, uint32_t n) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  using W = typename Word<T>::type;
  const T v = cs::bit_cast<T>(W(i)), neg = cs::bit_cast<T>(W(W(1) << (8 * sizeof(W) - 1)));
#ifdef FAULT_NOSIGN  // fabs that leaves the sign
  const T a = v;
#else
  const T a = cs::fabs(v);
#endif
  const uint64_t flags = uint64_t(cs::isnan(v)) | uint64_t(cs::isinf(v)) << 1 | uint64_t(cs::isfinite(v)) << 2 | uint64_t(cs::isnormal(v)) << 3 |
                         uint64_t(cs::signbit(v)) << 4 | uint64_t(cs::fpclassify(v) & 15) << 5;
  out[i] = code(v) | flags << 16 | code(a) << 25 | code(cs::copysign(v, neg)) << 41;
} };
template <class T> int run(cuda::stream_ref s, uint64_t* d, uint32_t n) {
  cuda::launch(s, cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims((n + 255) / 256)), Kernel<T>{}, d, n);
  return 0;
}
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  const uint32_t ns[] = {65536, 65536, 256, 256, 256}; uint32_t total = 0; for (uint32_t n : ns) total += n;
  cuda::stream stream{cuda::devices[0]}; uint64_t* d; std::vector<uint64_t> h(total); FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&d, total * 8) || cudaMemset(d, 0xC3, total * 8)) return 1;
  uint64_t* p = d;
  run<__half>(stream, p, ns[0]); p += ns[0];
  run<__nv_bfloat16>(stream, p, ns[1]); p += ns[1];
  run<__nv_fp8_e4m3>(stream, p, ns[2]); p += ns[2];
  run<__nv_fp8_e5m2>(stream, p, ns[3]); p += ns[3];
  run<__nv_fp8_e8m0>(stream, p, ns[4]);
  stream.sync();
  if (cudaMemcpy(h.data(), d, total * 8, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, total, to) != total) return 1;
  return std::fclose(to);
}
