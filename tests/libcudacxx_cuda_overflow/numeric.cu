// SPDX-License-Identifier: Apache-2.0
// The integer functions of <cuda/numeric> in a kernel: the same source for nvcc and for the emulator.   numeric IN OUT   IN from check.py --inputs names the inputs, which the kernel makes; OUT has six words for each input of each case: the value, whether it overflowed, and 0
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstring>
#include <type_traits>
#include <vector>
struct Words { uint32_t w[6]; };
using U = unsigned __int128; using S = __int128;
static_assert(std::is_same_v<decltype(cuda::add_overflow(U{}, U{})), cuda::overflow_result<U>>);
static_assert(std::is_same_v<decltype(cuda::add_overflow<int8_t>(1u, -1ll)), cuda::overflow_result<int8_t>>);
static_assert(std::is_same_v<decltype(cuda::saturating_overflow_cast<uint8_t>(1)), cuda::overflow_result<uint8_t>>);
__host__ __device__ inline uint32_t mix(uint32_t v) { v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; return v ^ v >> 16; }
// Of N bits: 0 with a small distance, the largest signed one, all ones, a carry at bit 64 or 32, or any bits
__host__ __device__ inline U operand(uint32_t i, uint32_t k, int bits) {
  const uint32_t r = mix(i * 2u + k + 0x9E3779B9u); const U ones = bits == 128 ? ~U(0) : (U(1) << bits) - 1, near = U(S(int(r >> 8 & 7u) - 3));
  U v = 0;
  switch (r & 7u) {
    case 0: v = near; break;
    case 1: v = (ones >> 1) + near; break;
    case 2: v = ones + near; break;
    case 3: v = (U(1) << (bits / 2)) + near; break;
    case 4: v = (ones >> (bits / 2)) + near; break;
    default: for (uint32_t j = 0; j < 4; j++) v = v << 32 | mix(r + j * 0x1234567u);
      if ((r & 7u) == 5u) v &= ones >> (r >> 8) % uint32_t(bits);
  }
  return v & ones;
}
template <class R> __host__ __device__ Words out(cuda::overflow_result<R> r) {
  const U v = U(S(r.value)); return {{uint32_t(v), uint32_t(v >> 32), uint32_t(v >> 64), uint32_t(v >> 96), uint32_t(r.overflow), 0u}};
}
#ifdef FAULT_LOST_CARRY  // the high half without the carry of the low one
template <class T> __device__ cuda::overflow_result<T> add(T x, T y) {
  auto r = cuda::add_overflow(x, y);
  if constexpr (sizeof(T) == 16 && std::is_same_v<T, U>) r.value = U(uint64_t(x >> 64) + uint64_t(y >> 64)) << 64 | uint64_t(r.value);
  return r;
}
#else
template <class T> __device__ cuda::overflow_result<T> add(T x, T y) { return cuda::add_overflow(x, y); }
#endif
template <class T, int OP> struct Same { __device__ void operator()(Words* p) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const T x = T(operand(i, 0, sizeof(T) * 8)); T y = T(operand(i, 1, sizeof(T) * 8));
  if (OP % 4 == 3 && y == 0) y = T(1);
  if constexpr (OP == 0) p[i] = out(add(x, y)); if constexpr (OP == 1) p[i] = out(cuda::sub_overflow(x, y));
  if constexpr (OP == 2) p[i] = out(cuda::mul_overflow(x, y)); if constexpr (OP == 3) p[i] = out(cuda::div_overflow(x, y));
  if constexpr (OP == 4) p[i] = out(cuda::saturating_add_overflow(x, y)); if constexpr (OP == 5) p[i] = out(cuda::saturating_sub_overflow(x, y));
  if constexpr (OP == 6) p[i] = out(cuda::saturating_mul_overflow(x, y)); if constexpr (OP == 7) p[i] = out(cuda::saturating_div_overflow(x, y));
} };
template <class R, class A, class B, int OP> struct Mixed { __device__ void operator()(Words* p) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const A x = A(operand(i, 0, sizeof(A) * 8)); B y = B(operand(i, 1, sizeof(B) * 8));
  if (OP == 3 && y == 0) y = B(1);
  if constexpr (OP == 0) p[i] = out(cuda::add_overflow<R>(x, y)); if constexpr (OP == 1) p[i] = out(cuda::sub_overflow<R>(x, y));
  if constexpr (OP == 2) p[i] = out(cuda::mul_overflow<R>(x, y)); if constexpr (OP == 3) p[i] = out(cuda::div_overflow<R>(x, y));
  if constexpr (OP == 4) p[i] = out(cuda::overflow_cast<R>(x)); if constexpr (OP == 5) p[i] = out(cuda::saturating_overflow_cast<R>(x));
} };
constexpr uint32_t kThreads = 256, kBlocks = 64, kInputs = kThreads * kBlocks;
struct Run {
  cuda::stream_ref stream; Words* p; FILE* f;
  template <class K> void one(K kernel) const {
    cudaMemset(p, 0xC3, kInputs * sizeof(Words));
    cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), kernel, p); stream.sync();
    std::vector<Words> v(kInputs); cudaMemcpy(v.data(), p, kInputs * sizeof(Words), cudaMemcpyDeviceToHost); std::fwrite(v.data(), sizeof(Words), kInputs, f);
  }
  template <class T> void same() const { one(Same<T, 0>{}); one(Same<T, 1>{}); one(Same<T, 2>{}); one(Same<T, 3>{}); one(Same<T, 4>{}); one(Same<T, 5>{}); one(Same<T, 6>{}); one(Same<T, 7>{}); }
  template <class R, class A, class B> void mixed() const { one(Mixed<R, A, B, 0>{}); one(Mixed<R, A, B, 1>{}); one(Mixed<R, A, B, 2>{}); one(Mixed<R, A, B, 3>{}); one(Mixed<R, A, B, 4>{}); one(Mixed<R, A, B, 5>{}); }
};
constexpr char kHead[] = "cuda-numeric-overflow 10 types 8 functions 6 mixed triples 16384 inputs\n";
int main(int argc, char** argv) {
  // IN has to name the inputs that the kernel makes, as check.py --inputs writes them: no other inputs can be taken for these
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {}; const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  static_assert(sizeof kHead < sizeof head, "the name of the inputs has to fit");
  if (from) std::fclose(from);
  cuda::stream stream{cuda::devices[0]}; Words* p; FILE* f = known ? std::fopen(argv[2], "wb") : nullptr;
  if (!f || cudaMalloc(&p, kInputs * sizeof(Words))) return 1;
  const Run r{stream, p, f};
  r.same<uint8_t>(); r.same<int8_t>(); r.same<uint16_t>(); r.same<int16_t>(); r.same<uint32_t>(); r.same<int32_t>(); r.same<uint64_t>(); r.same<int64_t>(); r.same<U>(); r.same<S>();
  r.mixed<uint32_t, int32_t, int32_t>(); r.mixed<int32_t, uint32_t, int64_t>(); r.mixed<uint64_t, int64_t, uint32_t>(); r.mixed<int8_t, uint64_t, int8_t>(); r.mixed<int64_t, U, S>(); r.mixed<U, int64_t, uint64_t>();
  return std::fclose(f);
}
