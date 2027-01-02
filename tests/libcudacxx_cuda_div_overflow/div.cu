// SPDX-License-Identifier: Apache-2.0
// cuda::div_overflow of <cuda/numeric> in a kernel: 36 pairs of operand types at their limits, to 8 result types, among them the
// default (the common type), and the form that writes the value to a reference. The same source for nvcc and for the emulator.
// div IN OUT: IN is the number of rows, then rows of (pair of operand types, lhs, rhs as 64 bits). OUT: 19 words for each row.
// FAULT_NAIVE divides with C++'s own operator / in the common type and checks the range after.
#include <cuda/devices>
#include <cuda/launch>
#include <cuda/numeric>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cs = cuda::std;
constexpr int kWords = 19;

static_assert(cs::is_same_v<decltype(cuda::div_overflow(int{1}, int{1})), cuda::overflow_result<int>>);
static_assert(cs::is_same_v<decltype(cuda::div_overflow(int8_t{1}, uint8_t{1})), cuda::overflow_result<int>>);
static_assert(cs::is_same_v<decltype(cuda::div_overflow(int32_t{1}, uint32_t{1})), cuda::overflow_result<uint32_t>>);
static_assert(cs::is_same_v<decltype(cuda::div_overflow<int16_t>(int64_t{1}, uint8_t{1})), cuda::overflow_result<int16_t>>);
static_assert(cs::is_same_v<decltype(cuda::div_overflow(cs::declval<long long&>(), 1, 1)), bool>);
static_assert(noexcept(cuda::div_overflow<uint8_t>(1, 1)));
static_assert(cuda::div_overflow<int8_t>(int8_t{-128}, int8_t{-1}).value == -128 && cuda::div_overflow<int8_t>(int8_t{-128}, int8_t{-1}).overflow);
static_assert(!cuda::div_overflow<int16_t>(int8_t{-128}, int8_t{-1}).overflow);

template <class T> __device__ uint64_t widen(T v) { return cs::is_signed_v<T> ? uint64_t(int64_t(v)) : uint64_t(v); }

template <class R, class L, class T> __device__ cuda::overflow_result<R> divide(L l, T r) {
#ifdef FAULT_NAIVE
  return cuda::overflow_cast<R>(static_cast<cs::common_type_t<L, T>>(l) / static_cast<cs::common_type_t<L, T>>(r));
#else
  return cuda::div_overflow<R>(l, r);
#endif
}

template <class R, class L, class T> __device__ void one(L l, T r, uint64_t* o) {
  const auto x = divide<R>(l, r);
  o[0] = widen(x.value);
  o[1] = uint64_t(x.overflow);
}

template <class L, class T> __device__ void row(uint64_t a, uint64_t b, uint64_t* o) {
  const L l = L(a);
  const T r = T(b);
  using C = cs::common_type_t<L, T>;
  one<C>(l, r, o + 0);
  one<int8_t>(l, r, o + 2); one<uint8_t>(l, r, o + 4); one<int16_t>(l, r, o + 6); one<int32_t>(l, r, o + 8);
  one<uint32_t>(l, r, o + 10); one<int64_t>(l, r, o + 12); one<uint64_t>(l, r, o + 14);
  int32_t v = 0x5a5a5a5a;
  const bool f = cuda::div_overflow(v, l, r);
  o[16] = widen(v);
  o[17] = uint64_t(f);
  o[18] = uint64_t(sizeof(C)) | uint64_t(cs::is_signed_v<C>) << 8 | uint64_t(cs::is_same_v<decltype(cuda::div_overflow(l, r)), cuda::overflow_result<C>>) << 9;
}

#define PAIR(n, L, T) case n: row<L, T>(a, b, o); break;
#define PAIRS(n, L) PAIR(n, L, int8_t) PAIR(n + 1, L, uint8_t) PAIR(n + 2, L, int32_t) PAIR(n + 3, L, uint32_t) PAIR(n + 4, L, int64_t) PAIR(n + 5, L, uint64_t)

struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out, unsigned n) const {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t p = in[3 * i], a = in[3 * i + 1], b = in[3 * i + 2];
  uint64_t* o = out + size_t(i) * kWords;
  switch (p) {
    PAIRS(0, int8_t) PAIRS(6, uint8_t) PAIRS(12, int32_t) PAIRS(18, uint32_t) PAIRS(24, int64_t) PAIRS(30, uint64_t)
    default: break;
  }
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  uint64_t n = 0;
  if (!from || !to || std::fread(&n, 8, 1, from) != 1 || n == 0 || n > (1u << 20)) return 1;
  std::vector<uint64_t> rows(3 * n), answers(n * kWords);
  if (std::fread(rows.data(), 8, 3 * n, from) != 3 * n) return 1;
  uint64_t *in, *out;
  if (cudaMalloc(&in, rows.size() * 8) || cudaMalloc(&out, answers.size() * 8) || cudaMemcpy(in, rows.data(), rows.size() * 8, cudaMemcpyHostToDevice)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(unsigned((n + 127) / 128))), Kernel{}, (const uint64_t*)in, out, unsigned(n));
  stream.sync();
  if (cudaMemcpy(answers.data(), out, answers.size() * 8, cudaMemcpyDeviceToHost) || std::fwrite(answers.data(), 8, answers.size(), to) != answers.size()) return 1;
  return std::fclose(to);
}
