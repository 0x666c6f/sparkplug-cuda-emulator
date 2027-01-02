// SPDX-License-Identifier: Apache-2.0
// cuda::std::midpoint of whole numbers and of pointers, in a kernel: the same source for nvcc and for the emulator.
// midpoint IN OUT: IN from check.py --inputs names the pairs, which the kernel makes; OUT has 16 bytes for each of 16,384 pairs (a, b), for (a, b) and then for (b, a), for each type
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128;
struct Three { char c[3]; };
static_assert(std::is_same_v<decltype(cuda::std::midpoint(int8_t{}, int8_t{})), int8_t> && std::is_same_v<decltype(cuda::std::midpoint(S{}, S{})), S> && noexcept(cuda::std::midpoint(1, 2)));
static_assert(std::is_same_v<decltype(cuda::std::midpoint((const Three*)nullptr, (const Three*)nullptr)), const Three*>);
static_assert(cuda::std::midpoint(INT32_MIN, INT32_MAX) == -1 && cuda::std::midpoint(INT32_MAX, INT32_MIN) == 0);
__host__ __device__ inline uint32_t mix(uint32_t v) { v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; return v ^ v >> 16; }
// The first 256 pairs are all pairs of 16 values: -3 to 2 or 3 beside 0 and beside the top bit, and the two quarters. The others are any bits, half of them with fewer
__host__ __device__ inline U operand(uint32_t i, uint32_t k, int bits) {
  const U top = U(1) << (bits - 1);
  if (i < 256u) { const uint32_t c = k ? i & 15u : i >> 4; return c < 7u ? U(S(int(c) - 3)) : c < 14u ? top + U(S(int(c) - 10)) : c == 14u ? top >> 1 : top + (top >> 1); }
  const uint32_t r = mix(i * 2u + k + 0x9E3779B9u); U v = 0;
  for (uint32_t j = 0; j < 4u; ++j) v = v << 32 | mix(r + j * 0x1234567u);
  if (r & 1u) { v &= bits == 128 ? ~U(0) : (U(1) << bits) - 1; v >>= (r >> 8) % uint32_t(bits); if (r & 2u) v = U(0) - v; }
  return v;
}
template <class T> __device__ T middle(T a, T b) {
#if defined FAULT_ORDER       // rounds to b, not to a
  return cuda::std::midpoint(b, a);
#elif defined FAULT_SIGNED    // the difference in the type itself: it wraps when a and b are far apart
  using V = cuda::std::make_unsigned_t<T>; const T d = T(V(V(b) - V(a))); return T(V(V(a) + V(T(d / T(2)))));
#else
  return cuda::std::midpoint(a, b);
#endif
}
template <class T> struct Whole { __device__ void operator()(U* p) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, n = gridDim.x * blockDim.x; constexpr int bits = sizeof(T) * 8; const U ones = ~U(0) >> (128 - bits);
  const T a = T(operand(i, 0, bits)), b = T(operand(i, 1, bits)); p[i] = U(middle<T>(a, b)) & ones; p[n + i] = U(middle<T>(b, a)) & ones;
} };
struct Pointers { __device__ void operator()(U* p, const Three* base) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, n = gridDim.x * blockDim.x; const Three *a = base + uint16_t(operand(i, 0, 16)), *b = base + uint16_t(operand(i, 1, 16));
#ifdef FAULT_ORDER
  p[i] = U(cuda::std::midpoint(b, a) - base); p[n + i] = U(cuda::std::midpoint(a, b) - base);
#else
  p[i] = U(cuda::std::midpoint(a, b) - base); p[n + i] = U(cuda::std::midpoint(b, a) - base);
#endif
} };
constexpr uint32_t kThreads = 256, kBlocks = 64, kPairs = kThreads * kBlocks;
constexpr char kHead[] = "cuda-std-midpoint 10 types and pointers 16384 pairs both orders mix\n";
struct Run { cuda::stream_ref stream; U* p; FILE* f;
  bool save() const { std::vector<U> v(kPairs * 2); return !cudaMemcpy(v.data(), p, kPairs * 32, cudaMemcpyDeviceToHost) && std::fwrite(v.data(), 16, v.size(), f) == v.size() && !cudaGetLastError(); }
  template <class K, class... A> bool run(K kernel, A... a) const { cudaMemset(p, 0xC3, kPairs * 32); cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), kernel, p, a...); stream.sync(); return save(); }
  template <class T> bool one() const { return run(Whole<T>{}); }
};
int main(int argc, char** argv) {
  // IN has to name the pairs that the kernel makes, as check.py --inputs writes them: no other inputs can be taken for these
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {}; const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  static_assert(sizeof kHead < sizeof head, "the name of the inputs has to fit");
  if (from) std::fclose(from);
  cuda::stream stream{cuda::devices[0]}; U* p; Three* base; FILE* f = known ? std::fopen(argv[2], "wb") : nullptr; if (!f || cudaMalloc(&p, kPairs * 32) || cudaMalloc(&base, 65536 * sizeof(Three))) return 1;
  const Run r{stream, p, f};
  bool ok = r.one<uint8_t>() && r.one<int8_t>() && r.one<uint16_t>() && r.one<int16_t>() && r.one<uint32_t>() && r.one<int32_t>() && r.one<uint64_t>() && r.one<int64_t>() && r.one<U>() && r.one<S>();
  ok = r.run(Pointers{}, (const Three*)base) && ok;
  return std::fclose(f) || !ok;
}
