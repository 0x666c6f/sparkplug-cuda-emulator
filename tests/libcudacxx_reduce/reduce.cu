// SPDX-License-Identifier: Apache-2.0
// The three overloads of cuda::std::reduce in a kernel: the same source for nvcc and for the emulator.
// reduce IN OUT: 528 rows for each of 10 types x 6 forms. A row is 640 bytes, the numbers from byte 64; the number to start from; the count; 48 bytes for the result, from byte 16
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
// a + b + a * b: in any order the same, as C++ asks of an operation here. 3 * total + 5 * now: shows the order that CUDA takes
template <class T> struct Circle { using V = cuda::std::make_unsigned_t<T>; __host__ __device__ constexpr T operator()(T a, T b) const { return T(V(U(V(a)) + U(V(b)) + U(V(a)) * U(V(b)))); } };
template <class T> struct Own { using V = cuda::std::make_unsigned_t<T>; __host__ __device__ constexpr T operator()(T total, T now) const { return T(V(U(V(total)) * 3u + U(V(now)) * 5u)); } };
constexpr bool plain() { int v[3] = {5, -7, 4}; return cuda::std::reduce(v, v + 3) == 2 && cuda::std::reduce(v, v + 3, 100) == 102 && cuda::std::reduce(v, v + 3, 2, Circle<int>{}) == -541 && cuda::std::reduce(v, v) == 0 && cuda::std::reduce(v, v, 9) == 9; }
static_assert(plain());
enum Form { kCircle, kOwn, kWide, kPlus, kPlusWide, kNone };  // with an operation, also with a total wider than the numbers; with plus, also so; from nothing
template <class T, int F> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; const T *v = reinterpret_cast<const T*>(r.cell + 64), *end = v + r.count; using A = cuda::std::conditional_t<(sizeof(T) > 4), U, uint64_t>; using R = cuda::std::conditional_t<F == kWide || F == kPlusWide, A, T>;
#ifdef FAULT_INIT     // starts from 0 whatever was given
  const R init = 0;
#else
  const R init = R(r.init);
#endif
  using Op = cuda::std::conditional_t<F == kOwn, Own<R>, Circle<R>>;
  R& result = *reinterpret_cast<R*>(r.result + 16);
  if constexpr (F <= kWide) {
#ifdef FAULT_PLUS     // the wrong operation
    result = cuda::std::reduce(v, end, init, cuda::std::plus<>{});
#else
    static_assert(cuda::std::is_same_v<decltype(cuda::std::reduce(v, end, init, Op{})), R>); result = cuda::std::reduce(v, end, init, Op{});
#endif
  } else if constexpr (F == kNone) { static_assert(cuda::std::is_same_v<decltype(cuda::std::reduce(v, end)), T>); result = cuda::std::reduce(v, end); }
  else { static_assert(cuda::std::is_same_v<decltype(cuda::std::reduce(v, end, init)), R>); result = cuda::std::reduce(v, end, init); }
} };
constexpr uint32_t kRows = 528;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<48>(), cuda::grid_dims(int(kRows / 48))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class T> bool forms() const { return one(Kernel<T, kCircle>{}) && one(Kernel<T, kOwn>{}) && one(Kernel<T, kWide>{}) && one(Kernel<T, kPlus>{}) && one(Kernel<T, kPlusWide>{}) && one(Kernel<T, kNone>{}); }
  template <class... T> bool all() const { return (forms<T>() && ...); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1;
  return !Run{stream, p, from, to}.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>() || std::fclose(to);
}
