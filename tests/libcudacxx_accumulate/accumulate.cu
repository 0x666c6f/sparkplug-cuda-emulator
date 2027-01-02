// SPDX-License-Identifier: Apache-2.0
// The two overloads of cuda::std::accumulate in a kernel: the same source for nvcc and for the emulator.
// accumulate IN OUT: 528 rows for each of 10 types x 6 forms. A row is 640 bytes, the numbers from byte 64; the number to start from; the count; 48 bytes for the result, from byte 16
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128;
struct Row { alignas(16) unsigned char cell[640]; U init; int32_t count, zero[3]; unsigned char result[48]; };
static_assert(sizeof(Row) == 720);
// a + b + a * b, and 3 * total + 5 * now, which shows the order
template <class T> struct Circle { using V = cuda::std::make_unsigned_t<T>; __host__ __device__ constexpr T operator()(T a, T b) const { return T(V(U(V(a)) + U(V(b)) + U(V(a)) * U(V(b)))); } };
template <class T> struct Own { using V = cuda::std::make_unsigned_t<T>; __host__ __device__ constexpr T operator()(T total, T now) const { return T(V(U(V(total)) * 3u + U(V(now)) * 5u)); } };
constexpr bool plain() { int v[3] = {5, -7, 4}; return cuda::std::accumulate(v, v + 3, 100) == 102 && cuda::std::accumulate(v, v + 3, 2, Own<int>{}) == ((2 * 3 + 5 * 5) * 3 - 7 * 5) * 3 + 4 * 5 && cuda::std::accumulate(v, v, 9) == 9 && cuda::std::accumulate(v, v, 9, Own<int>{}) == 9; }
static_assert(plain());
enum Form { kCircle, kOwn, kWide, kPlus, kPlusWide, kPlusNarrow };  // with an operation, also with a total wider than the numbers; with plus, also so, and with a narrower one
template <class T> struct Half { using type = T; }; template <> struct Half<uint16_t> { using type = uint8_t; }; template <> struct Half<int16_t> { using type = int8_t; }; template <> struct Half<uint32_t> { using type = uint16_t; }; template <> struct Half<int32_t> { using type = int16_t; };
template <> struct Half<uint64_t> { using type = uint32_t; }; template <> struct Half<int64_t> { using type = int32_t; }; template <> struct Half<U> { using type = uint64_t; }; template <> struct Half<S> { using type = int64_t; };
template <class T, int F> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; const T *v = reinterpret_cast<const T*>(r.cell + 64), *end = v + r.count; using A = cuda::std::conditional_t<(sizeof(T) > 4), U, uint64_t>; using R = cuda::std::conditional_t<F == kWide || F == kPlusWide, A, cuda::std::conditional_t<F == kPlusNarrow, typename Half<T>::type, T>>;
#ifdef FAULT_INIT     // starts from 0 whatever was given
  const R init = 0;
#else
  const R init = R(r.init);
#endif
  using Op = cuda::std::conditional_t<F == kOwn, Own<R>, Circle<R>>;
  const auto put = [&](auto x) { static_assert(cuda::std::is_same_v<decltype(x), R>); *reinterpret_cast<R*>(r.result + 16) = x; };
#ifdef FAULT_OPERATION   // the wrong operation: plus for the own one, a + b + a * b for plus
  if constexpr (F <= kWide) put(cuda::std::accumulate(v, end, init)); else put(cuda::std::accumulate(v, end, init, Circle<R>{}));
#else
  if constexpr (F <= kWide) put(cuda::std::accumulate(v, end, init, Op{})); else put(cuda::std::accumulate(v, end, init));
#endif
} };
constexpr uint32_t kRows = 528;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<48>(), cuda::grid_dims(int(kRows / 48))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class T> bool forms() const { return one(Kernel<T, kCircle>{}) && one(Kernel<T, kOwn>{}) && one(Kernel<T, kWide>{}) && one(Kernel<T, kPlus>{}) && one(Kernel<T, kPlusWide>{}) && one(Kernel<T, kPlusNarrow>{}); }
  template <class... T> bool all() const { return (forms<T>() && ...); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1;
  return !Run{stream, p, from, to}.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>() || std::fclose(to);
}
