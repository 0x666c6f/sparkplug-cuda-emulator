// SPDX-License-Identifier: Apache-2.0
// cuda::std::partial_sum over its own input, in a kernel: the same source for nvcc and for the emulator.
// partial IN OUT: 1,056 rows for each of 10 types without and with an operation of its own. A row is 640 bytes, the numbers from byte 64; their count; the place of the iterator that comes back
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
struct Row { alignas(16) unsigned char cell[640]; int32_t count, back; int64_t zero; };
static_assert(sizeof(Row) == 656);
constexpr int inplace() { int v[5] = {5, -7, 4, -4, 9}; const int* e = cuda::std::partial_sum(v, v + 5, v); return e == v + 5 && v[0] == 5 && v[1] == -2 && v[2] == 2 && v[3] == -2 && v[4] == 7; }
static_assert(inplace());
template <class T> struct Own { using V = cuda::std::make_unsigned_t<T>; __host__ __device__ constexpr T operator()(T total, T now) const { return T(V(U(V(total)) * 3u + U(V(now)) * 5u)); } };  // the two arguments count differently
template <class T, bool Op> struct Kernel { __device__ void operator()(Row* rows) const {
  Row& r = rows[blockIdx.x * blockDim.x + threadIdx.x]; T* v = reinterpret_cast<T*>(r.cell + 64); T *end = v + r.count, *back;
#if defined FAULT_PREVIOUS      // adds the original number before it, not the total up to there
  using V = cuda::std::make_unsigned_t<T>; T before = r.count ? v[0] : T(0);
  for (T* p = v + 1; p < end; ++p) { const T now = *p; *p = Op ? Own<T>{}(before, now) : T(V(V(before) + V(now))); before = now; } back = end;
#elif defined FAULT_EXCLUSIVE   // the total before each number, not with it
  T total = T(0); using V = cuda::std::make_unsigned_t<T>;
  for (T* p = v; p < end; ++p) { const T now = *p; *p = total; total = p == v ? now : Op ? Own<T>{}(total, now) : T(V(V(total) + V(now))); } back = end;
#else
  if constexpr (Op) back = cuda::std::partial_sum(v, end, v, Own<T>{}); else back = cuda::std::partial_sum(v, end, v);
#endif
  r.back = int(back - v);
} };
constexpr uint32_t kRows = 1056;
struct Run { cuda::stream_ref stream; Row* p; FILE *from, *to;
  template <class K> bool one(K kernel) const {
    std::vector<Row> v(kRows); if (std::fread(v.data(), sizeof(Row), kRows, from) != kRows || cudaMemcpy(p, v.data(), kRows * sizeof(Row), cudaMemcpyHostToDevice)) return false;
    cuda::launch(stream, cuda::make_config(cuda::block_dims<96>(), cuda::grid_dims(int(kRows / 96))), kernel, p); stream.sync();
    return !cudaMemcpy(v.data(), p, kRows * sizeof(Row), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Row), kRows, to) == kRows;
  }
  template <class... T> bool all() const { return ((one(Kernel<T, false>{}) && one(Kernel<T, true>{})) && ...); }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  cuda::stream stream{cuda::devices[0]}; Row* p; if (cudaMalloc(&p, kRows * sizeof(Row))) return 1;
  return !Run{stream, p, from, to}.all<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>() || std::fclose(to);
}
