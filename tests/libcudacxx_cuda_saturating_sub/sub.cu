// SPDX-License-Identifier: Apache-2.0
// cuda::saturating_sub_overflow of <cuda/numeric> in a kernel, for the 8 integer types of 8 to 64 bits, at and beside their limits,
// in both forms: the one that returns overflow_result<T> and the one that writes to a reference. The same source for nvcc and for
// the emulator. sub IN OUT: IN is the number of rows, then rows of (type, x, y as 64 bits). OUT: 4 words for each row.
// FAULT_WRAP uses cuda::sub_overflow, which sets the same flag but wraps instead of saturating.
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
constexpr int kWords = 4;

static_assert(cs::is_same_v<decltype(cuda::saturating_sub_overflow(int8_t{1}, int8_t{1})), cuda::overflow_result<int8_t>>);
static_assert(cs::is_same_v<decltype(cuda::saturating_sub_overflow(uint64_t{1}, uint64_t{1})), cuda::overflow_result<uint64_t>>);
static_assert(cs::is_same_v<decltype(cuda::saturating_sub_overflow(cs::declval<int&>(), 1, 1)), bool>);
static_assert(noexcept(cuda::saturating_sub_overflow(uint16_t{1}, uint16_t{2})));
static_assert(cuda::saturating_sub_overflow(int8_t{-128}, int8_t{1}).value == -128 && cuda::saturating_sub_overflow(int8_t{-128}, int8_t{1}).overflow);
static_assert(cuda::saturating_sub_overflow(int8_t{127}, int8_t{-1}).value == 127 && cuda::saturating_sub_overflow(uint8_t{0}, uint8_t{1}).value == 0);

template <class T> __device__ uint64_t widen(T v) { return cs::is_signed_v<T> ? uint64_t(int64_t(v)) : uint64_t(v); }

template <class T> __device__ void row(uint64_t a, uint64_t b, uint64_t* o) {
  const T x = T(a), y = T(b);
#ifdef FAULT_WRAP
  const cuda::overflow_result<T> r = cuda::sub_overflow(x, y);
  T v = r.value;
  const bool f = r.overflow;
#else
  const cuda::overflow_result<T> r = cuda::saturating_sub_overflow(x, y);
  T v = T(0x5a);
  const bool f = cuda::saturating_sub_overflow(v, x, y);
#endif
  o[0] = widen(r.value);
  o[1] = uint64_t(r.overflow);
  o[2] = widen(v);
  o[3] = uint64_t(f);
}

struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out, unsigned n) const {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t t = in[3 * i], a = in[3 * i + 1], b = in[3 * i + 2];
  uint64_t* o = out + size_t(i) * kWords;
  switch (t) {
    case 0: row<int8_t>(a, b, o); break;   case 1: row<uint8_t>(a, b, o); break;
    case 2: row<int16_t>(a, b, o); break;  case 3: row<uint16_t>(a, b, o); break;
    case 4: row<int32_t>(a, b, o); break;  case 5: row<uint32_t>(a, b, o); break;
    case 6: row<int64_t>(a, b, o); break;  default: row<uint64_t>(a, b, o); break;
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
