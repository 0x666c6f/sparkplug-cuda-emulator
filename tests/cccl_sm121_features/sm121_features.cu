// SPDX-License-Identifier: Apache-2.0
// The target questions of <nv/target> in a kernel and on the host, as nvcc -arch=sm_121a has them: every NV_HAS_FEATURE_SM_*a and *f,
// NV_PROVIDES_SM_120, NV_IS_EXACTLY_SM_121, NV_IS_DEVICE and NV_IS_HOST; and libcu++'s code behind NV_HAS_FEATURE_SM_120f: saturating_add
// and saturating_sub of 8-, 16- and 32-bit integers (add.sat.s8x4 and the others) and cuda::std::simd of 8-bit lanes (add.u8x4, min.s8x4,
// max.u8x4, ...). The same source for nvcc and for the emulator.
// sm121_features IN OUT: IN has 4,096 rows of 2 words; OUT gets 12 words of 8 bytes for each row, then the host's answers to the questions.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/__simd_>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <nv/target>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; namespace simd = cuda::std::simd;

__host__ __device__ inline uint64_t questions() {  // one bit for each, in this order
  uint64_t q = 0;
  NV_IF_TARGET(NV_HAS_FEATURE_SM_90a, (q |= 1ull << 0;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_100a, (q |= 1ull << 1;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_103a, (q |= 1ull << 2;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_107a, (q |= 1ull << 3;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_110a, (q |= 1ull << 4;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_120a, (q |= 1ull << 5;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_121a, (q |= 1ull << 6;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_100f, (q |= 1ull << 7;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_103f, (q |= 1ull << 8;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_107f, (q |= 1ull << 9;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_110f, (q |= 1ull << 10;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_120f, (q |= 1ull << 11;))
  NV_IF_TARGET(NV_HAS_FEATURE_SM_121f, (q |= 1ull << 12;))
  NV_IF_TARGET(NV_PROVIDES_SM_120, (q |= 1ull << 13;))
  NV_IF_TARGET(NV_IS_EXACTLY_SM_121, (q |= 1ull << 14;))
  NV_IF_TARGET(NV_IS_DEVICE, (q |= 1ull << 15;))
  NV_IF_TARGET(NV_IS_HOST, (q |= 1ull << 16;))
  return q;
}
template <class T> struct Bytes {  // lane i is byte i of w
  uint64_t w;
  template <class I> __host__ __device__ constexpr T operator()(I i) const noexcept { return T(uint8_t(w >> 8 * int(i))); }
};
template <class V> __device__ uint64_t lanes(const V& v) {
  uint64_t w = 0; for (int i = 0; i < 8; ++i) w |= uint64_t(cs::bit_cast<uint8_t>(v[i])) << (8 * i); return w;
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* o) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t a = in[2 * r], b = in[2 * r + 1]; o += 12 * r;
  o[0] = questions();
  o[1] = uint8_t(cs::saturating_add(int8_t(a), int8_t(b))) | uint64_t(uint8_t(cs::saturating_sub(int8_t(a >> 8), int8_t(b >> 8)))) << 8 |
         uint64_t(cs::saturating_add(uint8_t(a >> 16), uint8_t(b >> 16))) << 16 | uint64_t(cs::saturating_sub(uint8_t(a >> 24), uint8_t(b >> 24))) << 24;
  o[2] = uint16_t(cs::saturating_add(int16_t(a), int16_t(b))) | uint64_t(uint16_t(cs::saturating_sub(int16_t(a >> 16), int16_t(b >> 16)))) << 16 |
         uint64_t(cs::saturating_add(uint16_t(a >> 32), uint16_t(b >> 32))) << 32 | uint64_t(cs::saturating_sub(uint16_t(a >> 48), uint16_t(b >> 48))) << 48;
  o[3] = uint32_t(cs::saturating_add(int32_t(a), int32_t(b))) | uint64_t(cs::saturating_add(uint32_t(a >> 32), uint32_t(b >> 32))) << 32;
  o[4] = uint32_t(cs::saturating_sub(int32_t(a), int32_t(b))) | uint64_t(cs::saturating_sub(uint32_t(a >> 32), uint32_t(b >> 32))) << 32;
  const simd::vec<uint8_t, 8> ua(Bytes<uint8_t>{a}), ub(Bytes<uint8_t>{b});
  const simd::vec<int8_t, 8> sa(Bytes<int8_t>{a}), sb(Bytes<int8_t>{b});
  o[5] = lanes(ua + ub); o[6] = lanes(ua - ub); o[7] = lanes(simd::min(sa, sb)); o[8] = lanes(simd::max(ua, ub));
  o[9] = lanes(-sa); auto inc = ua; ++inc; o[10] = lanes(inc); o[11] = lanes(simd::min(ua, ub)) ^ lanes(simd::max(sa, sb)) << 1;
} };
constexpr uint32_t kThreads = 256, kBlocks = 16, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  std::vector<uint64_t> h(kRows * 12 + 1);
  if (!from || !to || std::fread(h.data(), 8, kRows * 2, from) != kRows * 2 || cudaMalloc(&in, kRows * 16) || cudaMalloc(&out, kRows * 96) ||
      cudaMemcpy(in, h.data(), kRows * 16, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 96)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 96, cudaMemcpyDeviceToHost)) return 1;
  h[kRows * 12] = questions();
  if (std::fwrite(h.data(), 8, h.size(), to) != h.size()) return 1;
  return std::fclose(to);
}
