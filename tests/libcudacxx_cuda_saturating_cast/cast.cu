// SPDX-License-Identifier: Apache-2.0
// cuda::saturating_overflow_cast of <cuda/numeric> in a kernel, from each of 8 integer types to each of 8, at the limits of
// every type and beside them. The same source for nvcc and for the emulator.
// cast IN OUT: IN is the number of rows, then rows of (source type, value as 64 bits). OUT: for each row and each of the 8
// target types, the value sign- or zero-extended to 64 bits, and the overflow flag. FAULT_WRAP casts without saturating.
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
constexpr int kTypes = 8, kWords = 2 * kTypes;

static_assert(cs::is_same_v<decltype(cuda::saturating_overflow_cast<int8_t>(int64_t{0})), cuda::overflow_result<int8_t>>);
static_assert(cs::is_same_v<decltype(cuda::saturating_overflow_cast<uint64_t>(int8_t{0})), cuda::overflow_result<uint64_t>>);
static_assert(cs::is_same_v<decltype(cuda::overflow_result<int>::value), int>);
static_assert(cs::is_same_v<decltype(cuda::overflow_result<int>::overflow), bool>);
static_assert(noexcept(cuda::saturating_overflow_cast<int16_t>(uint32_t{0})));
static_assert(cuda::saturating_overflow_cast<uint8_t>(-1).value == 0 && cuda::saturating_overflow_cast<uint8_t>(-1).overflow);
static_assert(cuda::saturating_overflow_cast<int8_t>(200u).value == 127 && bool(cuda::saturating_overflow_cast<int8_t>(200u)));

template <class T> __device__ uint64_t widen(T v) { return cs::is_signed_v<T> ? uint64_t(int64_t(v)) : uint64_t(v); }

template <class To, class From> __device__ void one(From x, uint64_t* o) {
#ifdef FAULT_WRAP
  const cuda::overflow_result<To> r{static_cast<To>(x), false};
#else
  const cuda::overflow_result<To> r = cuda::saturating_overflow_cast<To>(x);
#endif
  o[0] = widen(r.value);
  o[1] = uint64_t(r.overflow);
}

template <class From> __device__ void all(From x, uint64_t* o) {
  one<int8_t>(x, o + 0); one<uint8_t>(x, o + 2); one<int16_t>(x, o + 4); one<uint16_t>(x, o + 6);
  one<int32_t>(x, o + 8); one<uint32_t>(x, o + 10); one<int64_t>(x, o + 12); one<uint64_t>(x, o + 14);
}

struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out, unsigned n) const {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t t = in[2 * i], v = in[2 * i + 1];
  uint64_t* o = out + size_t(i) * kWords;
  switch (t) {
    case 0: all(int8_t(v), o); break;   case 1: all(uint8_t(v), o); break;
    case 2: all(int16_t(v), o); break;  case 3: all(uint16_t(v), o); break;
    case 4: all(int32_t(v), o); break;  case 5: all(uint32_t(v), o); break;
    case 6: all(int64_t(v), o); break;  default: all(uint64_t(v), o); break;
  }
} };

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  uint64_t n = 0;
  if (!from || !to || std::fread(&n, 8, 1, from) != 1 || n == 0 || n > (1u << 20)) return 1;
  std::vector<uint64_t> rows(2 * n), answers(n * kWords);
  if (std::fread(rows.data(), 8, 2 * n, from) != 2 * n) return 1;
  uint64_t *in, *out;
  if (cudaMalloc(&in, rows.size() * 8) || cudaMalloc(&out, answers.size() * 8) || cudaMemcpy(in, rows.data(), rows.size() * 8, cudaMemcpyHostToDevice)) return 1;
  cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(unsigned((n + 127) / 128))), Kernel{}, (const uint64_t*)in, out, unsigned(n));
  stream.sync();
  if (cudaMemcpy(answers.data(), out, answers.size() * 8, cudaMemcpyDeviceToHost) || std::fwrite(answers.data(), 8, answers.size(), to) != answers.size()) return 1;
  return std::fclose(to);
}
