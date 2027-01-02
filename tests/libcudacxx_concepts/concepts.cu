// SPDX-License-Identifier: Apache-2.0
// <cuda/std/concepts> in a kernel: 27 concepts asked of 12 types, a function that takes its path by them, and ranges::swap.
// The same source for nvcc and for the emulator.
// concepts IN OUT: IN has 2,048 rows of 3 words (a type, two values); OUT gets 4 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
struct Base { uint64_t v;
  friend __host__ __device__ bool operator==(const Base& a, const Base& b) { return a.v == b.v; }
  friend __host__ __device__ bool operator!=(const Base& a, const Base& b) { return a.v != b.v; } };
struct Derived : Base {};
struct MoveOnly { uint64_t v = 0; MoveOnly() = default; __host__ __device__ explicit MoveOnly(uint64_t x) : v(x) {}
  MoveOnly(MoveOnly&&) = default; MoveOnly& operator=(MoveOnly&&) = default; MoveOnly(const MoveOnly&) = delete; MoveOnly& operator=(const MoveOnly&) = delete; };
struct NoDefault { int n; __host__ __device__ NoDefault(int x) : n(x) {} };
struct Neg { __host__ __device__ long long operator()(long long x) const { return -x; } };
struct IsOdd { __host__ __device__ bool operator()(long long x) const { return x & 1; } };
struct Less { __host__ __device__ bool operator()(long long a, long long b) const { return a < b; } };
template <class T> __device__ constexpr uint64_t mask() {
  uint64_t m = 0; int i = 0;
  for (bool b : {cs::same_as<T, int>, cs::integral<T>, cs::signed_integral<T>, cs::unsigned_integral<T>, cs::floating_point<T>, cs::derived_from<T, Base>,
                 cs::convertible_to<T, long long>, cs::common_with<T, int>, cs::common_reference_with<T&, const T&>, cs::assignable_from<T&, const T&>,
                 cs::constructible_from<T, int>, cs::default_initializable<T>, cs::move_constructible<T>, cs::copy_constructible<T>, cs::destructible<T>,
                 cs::swappable<T>, cs::movable<T>, cs::copyable<T>, cs::semiregular<T>, cs::regular<T>, cs::equality_comparable<T>, cs::totally_ordered<T>,
                 cs::invocable<Neg, T>, cs::predicate<IsOdd, T>, cs::relation<Less, T, T>, cs::equivalence_relation<Less, T, T>, cs::strict_weak_order<Less, T, T>})
    m |= uint64_t(b) << i++;
  return m;
}
template <class T> __device__ T make(uint64_t v, int* arr) {
  if constexpr (cs::same_as<T, float>) return cs::bit_cast<float>(uint32_t(v));
  else if constexpr (cs::same_as<T, double>) return cs::bit_cast<double>(v);
  else if constexpr (cs::same_as<T, bool>) return v != 0;
  else if constexpr (cs::integral<T>) return T(v);
  else if constexpr (cs::same_as<T, Derived>) return Derived{{v}};
  else if constexpr (cs::same_as<T, Base>) return Base{v};
  else if constexpr (cs::same_as<T, MoveOnly>) return MoveOnly{v};
  else if constexpr (cs::same_as<T, NoDefault>) return NoDefault(int(uint32_t(v)));
  else return arr + v % 4;
}
template <class T> __device__ uint64_t enc(const T& x, const int* arr) {
  if constexpr (cs::same_as<T, float>) return cs::bit_cast<uint32_t>(x);
  else if constexpr (cs::same_as<T, double>) return cs::bit_cast<uint64_t>(x);
  else if constexpr (cs::same_as<T, bool>) return uint64_t(x);
  else if constexpr (cs::integral<T>) return uint64_t(cs::make_unsigned_t<T>(x));
  else if constexpr (cs::derived_from<T, Base> || cs::same_as<T, MoveOnly>) return x.v;
  else if constexpr (cs::same_as<T, NoDefault>) return uint32_t(x.n);
  else return uint64_t(x - arr);
}
template <class T> __device__ uint64_t path(const T& x) {  // the path that the concepts choose
  if constexpr (cs::signed_integral<T>) return uint64_t(int64_t(T(-x)));
  else if constexpr (cs::unsigned_integral<T>) return uint64_t(T(~x));
  else if constexpr (cs::floating_point<T>) return enc(x, nullptr) * 3 + 2;  // whole numbers: an operator of floats would give the NaN of the host
  else if constexpr (cs::derived_from<T, Base>) return x.v * 3 + 1;
  else if constexpr (cs::constructible_from<T, int> && !cs::copyable<T>) return x.v ^ 0x4D4F;
  else if constexpr (cs::constructible_from<T, int> && !cs::default_initializable<T>) return uint64_t(uint32_t(x.n)) + 7;
  else return 0;
}
template <class T> __device__ void row(uint64_t v, uint64_t w, uint64_t* o) {
  int arr[4] = {}; T a = make<T>(v, arr), b = make<T>(w, arr);
  o[0] = mask<T>(); o[1] = path(a);
#ifndef FAULT_NO_SWAP  // the values are not swapped
  cs::ranges::swap(a, b);
#endif
  o[2] = enc(a, arr); o[3] = enc(b, arr);
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 3 * r; uint64_t* o = out + 4 * r;
  switch (x[0] % 12) {
    case 0: row<int8_t>(x[1], x[2], o); break; case 1: row<uint16_t>(x[1], x[2], o); break; case 2: row<int>(x[1], x[2], o); break;
    case 3: row<unsigned long long>(x[1], x[2], o); break; case 4: row<float>(x[1], x[2], o); break; case 5: row<double>(x[1], x[2], o); break;
    case 6: row<bool>(x[1], x[2], o); break; case 7: row<Base>(x[1], x[2], o); break; case 8: row<Derived>(x[1], x[2], o); break;
    case 9: row<MoveOnly>(x[1], x[2], o); break; case 10: row<NoDefault>(x[1], x[2], o); break; default: row<int*>(x[1], x[2], o);
  }
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 4);
  if (!from || !to || std::fread(h.data(), 8, kRows * 3, from) != kRows * 3 || cudaMalloc(&in, kRows * 24) || cudaMalloc(&out, kRows * 32) || cudaMemcpy(in, h.data(), kRows * 24, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 32)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 32, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 4, to) != kRows * 4) return 1;
  return std::fclose(to);
}
