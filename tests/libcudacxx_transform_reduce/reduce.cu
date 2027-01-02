// SPDX-License-Identifier: Apache-2.0
// The three overloads of cuda::std::transform_reduce in a kernel: the same source for nvcc and for the emulator.
// reduce IN OUT: 528 rows for each of 10 types x 7 forms. A row is two lists of 640 bytes, their numbers from byte 64; the number to start from; the count; 48 bytes for the result, from byte 16
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/functional>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128;
struct Row { alignas(16) unsigned char one[640], two[640]; U init; int32_t count, zero[3]; unsigned char result[48]; };
static_assert(sizeof(Row) == 1360);
template <class T> using Bits = cuda::std::make_unsigned_t<T>;
// Two into one: a + b + a * b, in any order the same, as C++ asks here. 3 * total + 5 * now shows the order that CUDA takes
template <class T> struct Circle { __host__ __device__ constexpr T operator()(T a, T b) const {
#ifdef FAULT_REDUCE   // adds instead
  return T(Bits<T>(U(Bits<T>(a)) + U(Bits<T>(b))));
#else
  return T(Bits<T>(U(Bits<T>(a)) + U(Bits<T>(b)) + U(Bits<T>(a)) * U(Bits<T>(b))));
#endif
} };
template <class T> struct Own { __host__ __device__ constexpr T operator()(T total, T now) const {
#ifdef FAULT_REDUCE
  return T(Bits<T>(U(Bits<T>(total)) + U(Bits<T>(now))));
#else
  return T(Bits<T>(U(Bits<T>(total)) * 3u + U(Bits<T>(now)) * 5u));
#endif
} };
// The changes: of one number, 7 * a + 1; of a pair, 7 * a + 11 * b + 1. A may be wider than T
template <class T, class A> struct Change {
#ifdef FAULT_CHANGE   // the number as it is, and of a pair the first
  __host__ __device__ constexpr A operator()(T a) const { return A(a); }
  __host__ __device__ constexpr A operator()(T a, T) const { return A(a); }
#else
  __host__ __device__ constexpr A operator()(T a) const { return A(Bits<A>(U(S(a)) * 7u + 1u)); }
  __host__ __device__ constexpr A operator()(T a, T b) const { return A(Bits<A>(U(S(a)) * 7u + U(S(b)) * 11u + 1u)); }
#endif
};
constexpr bool plain() { int v[3] = {5, -7, 4}, w[3] = {2, 3, -1}; using C = Change<int, int>;
  return cuda::std::transform_reduce(v, v + 3, w, 100) == 85 && cuda::std::transform_reduce(v, v, w, 9) == 9 && cuda::std::transform_reduce(v, v, 9, Own<int>{}, C{}) == 9 && cuda::std::transform_reduce(v, v, w, 9, Own<int>{}, C{}) == 9
      && cuda::std::transform_reduce(v, v + 3, 2, Own<int>{}, C{}) == ((2 * 3 + 36 * 5) * 3 - 48 * 5) * 3 + 29 * 5 && cuda::std::transform_reduce(v, v + 3, w, 2, Own<int>{}, C{}) == ((2 * 3 + 58 * 5) * 3 - 15 * 5) * 3 + 18 * 5; }
#if !defined FAULT_REDUCE && !defined FAULT_CHANGE   // the wrong programs have to run
static_assert(plain());
#endif
enum Form { kOneCircle, kOneOwn, kOneWide, kTwoOwn, kTwoWide, kProduct, kProductWide };  // one list and two; a total of the type of the numbers or wider; plus of the products
template <class T, int F> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; const T *v = reinterpret_cast<const T*>(r.one + 64), *w = reinterpret_cast<const T*>(r.two + 64), *end = v + r.count;
  using A = cuda::std::conditional_t<(sizeof(T) > 4), U, uint64_t>; using R = cuda::std::conditional_t<F == kOneWide || F == kTwoWide || F == kProductWide, A, T>; using Op = cuda::std::conditional_t<F == kOneOwn || F == kTwoOwn, Own<R>, Circle<R>>; using C = Change<T, R>;
#ifdef FAULT_INIT     // starts from 0 whatever was given
  const R init = 0;
#else
  const R init = R(r.init);
#endif
  const auto put = [&](auto x) { static_assert(cuda::std::is_same_v<decltype(x), R>); *reinterpret_cast<R*>(r.result + 16) = x; };
  if constexpr (F <= kOneWide) put(cuda::std::transform_reduce(v, end, init, Op{}, C{}));
  else if constexpr (F <= kTwoWide) put(cuda::std::transform_reduce(v, end, w, init, Op{}, C{}));
  else put(cuda::std::transform_reduce(v, end, w, init));
} };
constexpr uint32_t kRows = 528;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<48>(), cuda::grid_dims(int(kRows / 48))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class T, int... F> bool forms(cuda::std::integer_sequence<int, F...>) const { return (one(Kernel<T, F>{}) && ...); }
  template <class... T> bool all() const { return (forms<T>(cuda::std::make_integer_sequence<int, 7>{}) && ...); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1;
  return !Run{stream, p, from, to}.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>() || std::fclose(to);
}
