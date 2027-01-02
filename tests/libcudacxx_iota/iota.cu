// SPDX-License-Identifier: Apache-2.0
// cuda::std::iota in a kernel: the same source for nvcc and for the emulator.
// iota IN OUT: 528 rows for each of 36 pairs of a list and a start. A row is 640 bytes, the list from byte 64; the start; the count
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
using U = unsigned __int128; using S = __int128; struct Three { char c[3]; }; using P = const Three*;
struct Row { alignas(16) unsigned char cell[640], start[16]; int32_t count, zero[3]; };
static_assert(sizeof(Row) == 672);
constexpr bool plain() { int v[4] = {9, 9, 9, 9}; cuda::std::iota(v, v + 3, -1); cuda::std::iota(v + 3, v + 3, 5); return v[0] == -1 && v[1] == 0 && v[2] == 1 && v[3] == 9; }
static_assert(plain());
template <class V> __device__ V more(V v, int n) { if constexpr (cuda::std::is_integral_v<V>) { using Bits = cuda::std::make_unsigned_t<V>; return V(Bits(Bits(v) + Bits(n))); } else return v + n; }
template <class T, class V> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; T *v = reinterpret_cast<T*>(r.cell + 64), *end = v + r.count; V start; memcpy(&start, r.start, sizeof start);
  if constexpr (cuda::std::is_pointer_v<V>) { int64_t at; memcpy(&at, r.start, 8); start = reinterpret_cast<P>(rows) + at; }
#if defined FAULT_STEP      // counts by two
  for (T* p = v; p != end; ++p) { *p = static_cast<T>(start); start = more(start, 2); }
#elif defined FAULT_FIRST   // begins one too late
  for (T* p = v; p != end; ++p) { start = more(start, 1); *p = static_cast<T>(start); }
#else
  cuda::std::iota(v, end, start);
#endif
  if constexpr (cuda::std::is_pointer_v<V>) for (T* p = v; p != end; ++p) { const int64_t at = *p - reinterpret_cast<P>(rows); memcpy(p, &at, 8); }   // an address differs from run to run
} };
constexpr uint32_t kRows = 528;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<48>(), cuda::grid_dims(int(kRows / 48))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class T, class Wide, class Narrow> bool whole() const { return one(Kernel<T, T>{}) && one(Kernel<T, Wide>{}) && one(Kernel<T, Narrow>{}); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1; const Run r{stream, p, from, to};
  const bool ok = r.whole<uint8_t, uint64_t, int8_t>() && r.whole<int8_t, uint64_t, uint8_t>() && r.whole<uint16_t, uint64_t, uint8_t>() && r.whole<int16_t, uint64_t, int8_t>() && r.whole<uint32_t, uint64_t, uint16_t>() && r.whole<int32_t, uint64_t, int16_t>()
      && r.whole<uint64_t, U, uint32_t>() && r.whole<int64_t, U, int32_t>() && r.whole<U, U, uint64_t>() && r.whole<S, U, int64_t>()
      && r.one(Kernel<float, float>{}) && r.one(Kernel<double, double>{}) && r.one(Kernel<float, int32_t>{}) && r.one(Kernel<int32_t, float>{}) && r.one(Kernel<double, float>{}) && r.one(Kernel<P, P>{});
  return !ok || std::fclose(to);
}
