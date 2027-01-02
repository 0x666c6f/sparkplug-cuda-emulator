// SPDX-License-Identifier: Apache-2.0
// Every 16-bit input of two groups of FP16/BF16 functions: the same source for nvcc and for the emulator.
//   allinputs OUT   OUT: the 56 results below as columns, each the results for a = 0 .. 65535 in order, little-endian:
//                   16 columns of 16-bit words, then 40 columns of 32-bit words.
// Results 0-15: __short2half_{rn,rz,rd,ru}(a), __ushort2half_{rn,rz,rd,ru}(a), then the same for __nv_bfloat16, as the storage word.
// Results 16-55: for __half2 then __nv_bfloat162, the one-operand x2 functions below on the pair whose high lane is a and whose low lane
// is P(a), as the whole storage word of both lanes (low lane in bits 0-15).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifdef __CUDACC__
#define API __device__
#else
#define API
#endif
constexpr int kShort = 16, kPair = 20, kWide = 2 * kPair, kRows = 65536;
API constexpr uint32_t P(uint32_t a) { return (a * 40503u + 17u) & 65535u; }

#ifdef FAULT_DIRECTION  // _rd and _ru exchanged in the eight conversions that have them
#define RD ru
#define RU rd
#else
#define RD rd
#define RU ru
#endif
#define CAT(a, b) a##b
#define XCAT(a, b) CAT(a, b)

API inline void shorts(uint32_t a, uint16_t* o) {
  const short s = short(uint16_t(a));
  const unsigned short u = uint16_t(a);
  o[0] = __half_as_ushort(__short2half_rn(s)); o[1] = __half_as_ushort(__short2half_rz(s));
  o[2] = __half_as_ushort(XCAT(__short2half_, RD)(s)); o[3] = __half_as_ushort(XCAT(__short2half_, RU)(s));
  o[4] = __half_as_ushort(__ushort2half_rn(u)); o[5] = __half_as_ushort(__ushort2half_rz(u));
  o[6] = __half_as_ushort(XCAT(__ushort2half_, RD)(u)); o[7] = __half_as_ushort(XCAT(__ushort2half_, RU)(u));
  o[8] = __bfloat16_as_ushort(__short2bfloat16_rn(s)); o[9] = __bfloat16_as_ushort(__short2bfloat16_rz(s));
  o[10] = __bfloat16_as_ushort(XCAT(__short2bfloat16_, RD)(s)); o[11] = __bfloat16_as_ushort(XCAT(__short2bfloat16_, RU)(s));
  o[12] = __bfloat16_as_ushort(__ushort2bfloat16_rn(u)); o[13] = __bfloat16_as_ushort(__ushort2bfloat16_rz(u));
  o[14] = __bfloat16_as_ushort(XCAT(__ushort2bfloat16_, RD)(u)); o[15] = __bfloat16_as_ushort(XCAT(__ushort2bfloat16_, RU)(u));
}

API inline uint32_t bits(__half2 v) { return uint32_t(__half_as_ushort(__low2half(v))) | uint32_t(__half_as_ushort(__high2half(v))) << 16; }
API inline uint32_t bits(__nv_bfloat162 v) {
  return uint32_t(__bfloat16_as_ushort(__low2bfloat16(v))) | uint32_t(__bfloat16_as_ushort(__high2bfloat16(v))) << 16;
}
API inline __half2 pair(uint32_t lo, uint32_t hi, __half2) { return __halves2half2(__ushort_as_half((unsigned short)lo), __ushort_as_half((unsigned short)hi)); }
API inline __nv_bfloat162 pair(uint32_t lo, uint32_t hi, __nv_bfloat162) {
  return __halves2bfloat162(__ushort_as_bfloat16((unsigned short)lo), __ushort_as_bfloat16((unsigned short)hi));
}

// The 20 functions, in order: h2trunc h2ceil h2floor h2rint h2sqrt h2rsqrt h2rcp h2log h2log2 h2log10 h2exp h2exp2 h2exp10 h2sin h2cos h2tanh
// h2tanh_approx __habs2 __hneg2 __hisnan2.
template <class T2>
API inline void pairs(uint32_t a, uint32_t* o) {
#ifdef FAULT_LANES  // the two lanes of the operand exchanged
  const T2 v = pair(a, P(a), T2());
#else
  const T2 v = pair(P(a), a, T2());
#endif
  int r = 0;
  o[r++] = bits(h2trunc(v)); o[r++] = bits(h2ceil(v)); o[r++] = bits(h2floor(v)); o[r++] = bits(h2rint(v));
  o[r++] = bits(h2sqrt(v)); o[r++] = bits(h2rsqrt(v)); o[r++] = bits(h2rcp(v)); o[r++] = bits(h2log(v)); o[r++] = bits(h2log2(v));
  o[r++] = bits(h2log10(v)); o[r++] = bits(h2exp(v)); o[r++] = bits(h2exp2(v)); o[r++] = bits(h2exp10(v)); o[r++] = bits(h2sin(v));
  o[r++] = bits(h2cos(v)); o[r++] = bits(h2tanh(v)); o[r++] = bits(h2tanh_approx(v)); o[r++] = bits(__habs2(v)); o[r++] = bits(__hneg2(v));
  o[r++] = bits(__hisnan2(v));
}

API inline void answers(uint32_t a, uint16_t* n, uint32_t* w) {
  shorts(a, n);
  pairs<__half2>(a, w);
  pairs<__nv_bfloat162>(a, w + kPair);
#ifdef FAULT_FLIP  // one result bit changed in each of the 56 results, at a = 0x3C00
  if (a == 0x3C00) {
    for (int k = 0; k < kShort; ++k) n[k] ^= 1;
    for (int k = 0; k < kWide; ++k) w[k] ^= 1u << 16;
  }
#endif
}

#ifdef __CUDACC__
__global__ void rows_kernel(uint16_t* narrow, uint32_t* wide) {
  const uint32_t a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= uint32_t(kRows)) return;
  uint16_t n[kShort];
  uint32_t w[kWide];
  answers(a, n, w);
  for (int k = 0; k < kShort; ++k) narrow[size_t(k) * kRows + a] = n[k];
  for (int k = 0; k < kWide; ++k) wide[size_t(k) * kRows + a] = w[k];
}
#endif

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::vector<uint16_t> narrow(size_t(kShort) * kRows);
  std::vector<uint32_t> wide(size_t(kWide) * kRows);
#ifdef __CUDACC__
  uint16_t* dn; uint32_t* dw;
  if (cudaMalloc(&dn, narrow.size() * 2) || cudaMalloc(&dw, wide.size() * 4)) return 3;
  rows_kernel<<<kRows / 256, 256>>>(dn, dw);
  if (cudaMemcpy(narrow.data(), dn, narrow.size() * 2, cudaMemcpyDeviceToHost) || cudaMemcpy(wide.data(), dw, wide.size() * 4, cudaMemcpyDeviceToHost) ||
      cudaGetLastError() != cudaSuccess) return 3;
#else
  for (uint32_t a = 0; a < uint32_t(kRows); ++a) {
    uint16_t n[kShort];
    uint32_t w[kWide];
    answers(a, n, w);
    for (int k = 0; k < kShort; ++k) narrow[size_t(k) * kRows + a] = n[k];
    for (int k = 0; k < kWide; ++k) wide[size_t(k) * kRows + a] = w[k];
  }
#endif
  FILE* out = std::fopen(argv[1], "wb");
  return !out || std::fwrite(narrow.data(), 2, narrow.size(), out) != narrow.size() || std::fwrite(wide.data(), 4, wide.size(), out) != wide.size() ||
         std::fclose(out);
}
