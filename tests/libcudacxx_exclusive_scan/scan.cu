// SPDX-License-Identifier: Apache-2.0
// cuda::std::exclusive_scan over its own input, from a number that is not 0, in a kernel: the same source for nvcc and for the emulator.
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
constexpr int inplace() { int v[4] = {5, -7, 4, 99}; const int* e = cuda::std::exclusive_scan(v, v + 4, v, 100); return e == v + 4 && v[0] == 100 && v[1] == 105 && v[2] == 98 && v[3] == 102; }
static_assert(inplace());
template <class T> struct Own { using V = cuda::std::make_unsigned_t<T>; __device__ T operator()(T total, T now) const { return T(V(U(V(total)) * 3u + U(V(now)) * 5u)); } };  // the two arguments count differently
template <class A> struct Fold { __device__ A operator()(A total, A now) const { const A r = A(total * 3u + now * 5u); return A(r ^ (r >> (sizeof(A) * 4))); } };  // the upper half of the total comes down
enum Form { kPlus, kOwn, kWide };  // plus, not given; an operation; an operation with a total wider than the numbers
template <class T, class A, class Op> __device__ T* scan(T* v, T* end, A init, Op op) {
#if defined FAULT_INCLUSIVE   // each total has its own number too
  return cuda::std::inclusive_scan(v, end, v, op, init);
#elif defined FAULT_STALE     // reads each number after it was overwritten
  for (T* p = v; p != end; ++p) { *p = T(init); init = A(op(init, *p)); } return end;
#else
  return cuda::std::exclusive_scan(v, end, v, init, op);
#endif
}
template <class T, int F> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; T* v = reinterpret_cast<T*>(r.cell + 64); T *end = v + r.count, *back; using A = cuda::std::conditional_t<(sizeof(T) > 4), U, uint64_t>;
#ifdef FAULT_INIT     // starts from 0 whatever was given
  const U init = 0;
#else
  const U init = r.init;
#endif
#if defined FAULT_INCLUSIVE || defined FAULT_STALE
  if constexpr (F == kPlus) back = scan(v, end, T(init), cuda::std::plus<>{});
#else
  if constexpr (F == kPlus) back = cuda::std::exclusive_scan(v, end, v, T(init));
#endif
  if constexpr (F == kOwn) back = scan(v, end, T(init), Own<T>{});
  if constexpr (F == kWide) back = scan(v, end, A(init), Fold<A>{});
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
