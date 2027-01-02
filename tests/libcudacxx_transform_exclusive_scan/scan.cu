// SPDX-License-Identifier: Apache-2.0
// cuda::std::transform_exclusive_scan over its own input, from a number that is not 0, in a kernel: the same source for nvcc and for the emulator.
// scan IN OUT: 1,056 rows for each of 10 types x 3 forms. A row is 640 bytes, the numbers from byte 64; the number to start from; the count; the place of the iterator that comes back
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
struct Row { alignas(16) unsigned char cell[640]; U init; int32_t count, back; int64_t zero; };
static_assert(sizeof(Row) == 672);
struct Double { __host__ __device__ constexpr int operator()(int v) const { return 2 * v; } };
constexpr int inplace() { int v[4] = {5, -7, 4, 99}; const int* e = cuda::std::transform_exclusive_scan(v, v + 4, v, 100, cuda::std::plus<>{}, Double{}); return e == v + 4 && v[0] == 100 && v[1] == 110 && v[2] == 96 && v[3] == 104; }
static_assert(inplace());
template <class T> struct Own { using V = cuda::std::make_unsigned_t<T>; __device__ T operator()(T total, T now) const { return T(V(U(V(total)) * 3u + U(V(now)) * 5u)); } };  // the two arguments count differently
template <class A> struct Fold { __device__ A operator()(A total, A now) const { const A r = A(total * 3u + now * 5u); return A(r ^ (r >> (sizeof(A) * 4))); } };  // the upper half of the total comes down
// The changes of a number: turned over; 7 * number + 1; and one to a wider type
#ifdef FAULT_PLAIN    // no change at all
template <class T> struct Turn { __device__ T operator()(T v) const { return v; } };
template <class T> using Line = Turn<T>; template <class T, class A> struct Widen { __device__ A operator()(T v) const { return A(v); } };
#else
template <class T> struct Turn { __device__ T operator()(T v) const { return T(~v); } };
template <class T> struct Line { using V = cuda::std::make_unsigned_t<T>; __device__ T operator()(T v) const { return T(V(U(V(v)) * 7u + 1u)); } };
template <class T, class A> struct Widen { __device__ A operator()(T v) const { return A(A(v) * 0x10001u + 3u); } };
#endif
enum Form { kPlus, kOwn, kWide };  // plus; an operation; an operation with a total and a change wider than the numbers
template <class T, class A, class Op, class Change> __device__ T* scan(T* v, T* end, A init, Op op, Change change) {
#ifdef FAULT_INCLUSIVE   // each total has its own number too
  return cuda::std::transform_inclusive_scan(v, end, v, op, change, init);
#else
  return cuda::std::transform_exclusive_scan(v, end, v, init, op, change);
#endif
}
template <class T, int F> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; T* v = reinterpret_cast<T*>(r.cell + 64); T *end = v + r.count, *back; using A = cuda::std::conditional_t<(sizeof(T) > 4), U, uint64_t>;
#ifdef FAULT_INIT     // starts from 0 whatever was given
  const U init = 0;
#else
  const U init = r.init;
#endif
  if constexpr (F == kPlus) back = scan(v, end, T(init), cuda::std::plus<>{}, Turn<T>{});
  if constexpr (F == kOwn) back = scan(v, end, T(init), Own<T>{}, Line<T>{});
  if constexpr (F == kWide) back = scan(v, end, A(init), Fold<A>{}, Widen<T, A>{});
  r.back = int(back - v);
} };
constexpr uint32_t kRows = 1056;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<96>(), cuda::grid_dims(int(kRows / 96))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class T> bool forms() const { return one(Kernel<T, kPlus>{}) && one(Kernel<T, kOwn>{}) && one(Kernel<T, kWide>{}); }
  template <class... T> bool all() const { return (forms<T>() && ...); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1;
  return !Run{stream, p, from, to}.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>() || std::fclose(to);
}
