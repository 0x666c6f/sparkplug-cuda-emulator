// SPDX-License-Identifier: Apache-2.0
// <cuda/utility> in a kernel: cuda::in_range for 10 types (with signed zeros, infinities and NaN for float and double), and the four
// forms of cuda::static_for. The same source for nvcc and for the emulator.
// utility IN OUT: IN has 2,048 rows of 4 words (a type, a value, a start, an end); OUT gets 4 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda/utility>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
template <class T> __device__ T as(uint64_t v) {
  if constexpr (cs::is_same_v<T, float>) return cs::bit_cast<float>(uint32_t(v));
  else if constexpr (cs::is_same_v<T, double>) return cs::bit_cast<double>(v);
  else return T(v);
}
template <class T> __device__ uint64_t range(const uint64_t* x) {
#ifdef FAULT_OPEN  // the end left out, as in a half-open range
  return as<T>(x[1]) >= as<T>(x[2]) && as<T>(x[1]) < as<T>(x[3]);
#else
  return cuda::in_range(as<T>(x[1]), as<T>(x[2]), as<T>(x[3]));
#endif
}
static_assert(cuda::in_range(5u, 5u, 5u) && !cuda::in_range(-1, 0, 3) && noexcept(cuda::in_range(1.0, 0.0, 2.0)));
// functors: static_for calls them from host and device code alike
struct Bytes { template <class I> __host__ __device__ void operator()(I i, uint64_t& a, uint64_t v) const { a = a * 31 + (v >> (8 * I::value) & 0xFF) * (I::value + 1); } };
struct Shifts { template <class I> __host__ __device__ void operator()(I, uint64_t& b, uint64_t v) const { static_assert(I::value % 3 == 2); b += v << I::value; } };
struct Products { template <class I> __host__ __device__ void operator()(I i, uint64_t& c, uint64_t v) const { static_assert(cs::is_same_v<typename I::value_type, uint16_t>); c ^= v * (uint64_t(i) + 7); } };
struct Digits { template <class I> __host__ __device__ void operator()(I, uint64_t& d, uint64_t v) const { d = d * 3 + (v >> I::value) % 5; } };
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 4 * r; uint64_t* o = out + 4 * r;
  switch (x[0] % 10) {
    case 0: o[0] = range<int8_t>(x); break; case 1: o[0] = range<uint8_t>(x); break; case 2: o[0] = range<int16_t>(x); break;
    case 3: o[0] = range<uint16_t>(x); break; case 4: o[0] = range<int32_t>(x); break; case 5: o[0] = range<uint32_t>(x); break;
    case 6: o[0] = range<int64_t>(x); break; case 7: o[0] = range<uint64_t>(x); break; case 8: o[0] = range<float>(x); break; default: o[0] = range<double>(x);
  }
  uint64_t a = 0, b = 0, c = 0, d = 0;
  cuda::static_for<8>(Bytes{}, a, x[1]);
  cuda::static_for<int, 2, 20, 3>(Shifts{}, b, x[2] + x[3]);
  cuda::static_for<uint16_t, 5>(Products{}, c, x[3]);
  cuda::static_for<10, 0, -2>(Digits{}, d, x[1]);
  o[1] = a; o[2] = b; o[3] = c ^ d << 40;
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 4);
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 32) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 32)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 32, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 4, to) != kRows * 4) return 1;
  return std::fclose(to);
}
