// SPDX-License-Identifier: Apache-2.0
// The functions of <cuda/cmath> on whole numbers, in a kernel: the same source for nvcc and for the emulator.   integer IN OUT   IN from check.py --inputs names the inputs, which the kernel makes; OUT has 16 bytes for each of 16,384 inputs of each function and type
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128;
static_assert(std::is_same_v<decltype(cuda::mul_hi(S{}, S{})), S> && std::is_same_v<decltype(cuda::isqrt(int8_t{})), int8_t> && std::is_same_v<decltype(cuda::ilog10(U{1})), int> && std::is_same_v<decltype(cuda::uabs(int8_t{})), uint8_t>);
static_assert(cuda::mul_hi(~0ull, ~0ull) == ~0ull - 1 && cuda::isqrt(99) == 9);
__host__ __device__ inline uint32_t mix(uint32_t v) { v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; return v ^ v >> 16; }
// Of N bits: beside 0, the largest signed one, all ones, a power of two; the rest any bits, half of them with fewer
__host__ __device__ inline U operand(uint32_t i, uint32_t k, int bits) {
  const uint32_t r = mix(i * 2u + k + 0x9E3779B9u); const U ones = bits == 128 ? ~U(0) : (U(1) << bits) - 1, near = U(S(int(r >> 8 & 7u) - 3)); U v = 0;
  switch (r & 7u) {
    case 0: v = near; break;
    case 1: v = (ones >> 1) + near; break;
    case 2: v = ones + near; break;
    case 3: case 4: v = (U(1) << (r >> 11) % uint32_t(bits)) + ((r & 8u) ? U(0) : near); break;
    default: for (uint32_t j = 0; j < 4; j++) v = v << 32 | mix(r + j * 0x1234567u); if (r & 1u) v = (v & ones) >> (r >> 8) % uint32_t(bits);
  }
  return v & ones;
}
#ifdef FAULT_LOW_HALF  // the low half of the product
template <class T> __device__ T high(T x, T y) { return T(std::make_unsigned_t<T>(x) * std::make_unsigned_t<T>(y)); }
template <> __device__ U high(U x, U y) { return x * y; }
template <> __device__ S high(S x, S y) { return S(U(x) * U(y)); }
#else
template <class T> __device__ T high(T x, T y) { return cuda::mul_hi(x, y); }
#endif
constexpr int kFunctions = 16;
template <class T, int F> struct Kernel { __device__ void operator()(U* p) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; constexpr int n = sizeof(T) * 8; const U ones = n == 128 ? ~U(0) : (U(1) << n) - 1, top = T(-1) < T(0) ? ones >> 1 : ones;
  const U a = operand(i, 0, n), b = operand(i, 1, n); const T x = T(a), y = T(b), up = T((a & top) ? (a & top) : U(1)), low = T(a & top >> 1), of = T((b & top >> 1) ? (b & top >> 1) : U(1)); const int e = int(mix(i + 77u) % 140u);
  U r = 0;
  if constexpr (F == 0) r = U(S(high<T>(x, y)));
  if constexpr (F == 1) r = U(cuda::isqrt(T(a & top)));
  if constexpr (F == 2) r = U(cuda::ilog2(up));
  if constexpr (F == 3) r = U(cuda::ceil_ilog2(up));
  if constexpr (F == 4) r = U(cuda::ilog10(up));
  if constexpr (F == 5) r = U(S(cuda::ipow(x, e)));
  if constexpr (F == 6) r = U(S(cuda::neg(x)));
  if constexpr (F == 7) r = U(cuda::uabs(x));
  if constexpr (F == 8) r = U(cuda::ceil_div(T(a & top), T((b & top) ? (b & top) : U(1))));
  if constexpr (F == 9) r = U(cuda::round_up(low, of));
  if constexpr (F == 10) r = U(cuda::round_down(low, of));
  if constexpr (F == 11) r = U(cuda::is_power_of_two(up));
  if constexpr (F == 12) r = U(cuda::next_power_of_two(T((a & top >> 2) + 1)));
  if constexpr (F == 13) r = U(cuda::prev_power_of_two(up));
  if constexpr (F == 14) r = U(T(a & top) / cuda::fast_mod_div<T>(T((b & top) ? (b & top) : U(1))));
  if constexpr (F == 15) r = U(T(a & top) % cuda::fast_mod_div<T>(T((b & top) ? (b & top) : U(1))));
  p[i] = r & ones;
} };
constexpr uint32_t kThreads = 256, kBlocks = 64, kInputs = kThreads * kBlocks;
constexpr char kHead[] = "cuda-cmath-integer 10 types 16 functions 16384 inputs mix 0x9E3779B9\n";
struct Run { cuda::stream_ref stream; U* p; FILE* f;
  template <class T, int... F> void all(std::integer_sequence<int, F...>) const { (one(Kernel<T, F>{}), ...); }
  template <class K> void one(K kernel) const { cudaMemset(p, 0xC3, kInputs * 16); cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), kernel, p); stream.sync();
    std::vector<U> v(kInputs); cudaMemcpy(v.data(), p, kInputs * 16, cudaMemcpyDeviceToHost); std::fwrite(v.data(), 16, kInputs, f); }
};
int main(int argc, char** argv) {
  // IN has to name the inputs that the kernel makes, as check.py --inputs writes them: no other inputs can be taken for these
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {}; const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  if (from) std::fclose(from);
  cuda::stream stream{cuda::devices[0]}; U* p; FILE* f = known ? std::fopen(argv[2], "wb") : nullptr; if (!f || cudaMalloc(&p, kInputs * 16)) return 1;
  const Run r{stream, p, f}; const std::make_integer_sequence<int, kFunctions> s;
  r.all<uint8_t>(s); r.all<int8_t>(s); r.all<uint16_t>(s); r.all<int16_t>(s); r.all<uint32_t>(s); r.all<int32_t>(s); r.all<uint64_t>(s); r.all<int64_t>(s); r.all<U>(s); r.all<S>(s);
  return std::fclose(f);
}
