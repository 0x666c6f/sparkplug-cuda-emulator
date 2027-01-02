// SPDX-License-Identifier: Apache-2.0
// (A null output pointer crashes CUDA 13.5 on a GB10, gate 2329, so it is not asked.)
// cudaOccupancyAvailableDynamicSMemPerBlock and the refusals of the occupancy queries for null and non-kernel functions, with cudaGetLastError.
#include <cuda_runtime.h>
#include <cstdio>

template <int N> __global__ void k(int* p) { p[threadIdx.x] = N; }
static void host_only() {}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

int main() {
  cudaFree(nullptr);
  for (int blocks : {-1, 0, 1, 2, 3, 5, 7, 8, 11, 12, 16, 23, 24, 25}) for (int t : {-1, 0, 1, 32, 64, 65, 96, 256, 500, 1024, 1025}) {
    size_t s = 5; const int e = cudaOccupancyAvailableDynamicSMemPerBlock(&s, k<0>, blocks, t); const int l = cudaGetLastError();
    printf("available %d %d: %zu, error %d, last %d\n", blocks, t, s, e, l);
  }
  size_t s = 5; int n = -5;
  LAST("available null function", cudaOccupancyAvailableDynamicSMemPerBlock(&s, (const void*)nullptr, 1, 32));
  LAST("available not a kernel", cudaOccupancyAvailableDynamicSMemPerBlock(&s, (const void*)&host_only, 1, 32));
  printf("available outputs %zu\n", s);
  LAST("active null function", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (const void*)nullptr, 32, 0));
  LAST("active not a kernel", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (const void*)&host_only, 32, 0));
  LAST("activeflags null function", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, (const void*)nullptr, 32, 0, 1));
  LAST("activeflags not a kernel", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, (const void*)&host_only, 32, 0, 1));
  printf("active outputs %d\n", n);
  const auto fail = [&] { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k<1>, 0, 0); };
  fail(); LAST("then available", cudaOccupancyAvailableDynamicSMemPerBlock(&s, k<1>, 1, 32));
  fail(); LAST("then active", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k<1>, 32, 0));
  fail(); LAST("then activeflags", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, k<1>, 32, 0, 1));
  printf("then outputs %zu %d\n", s, n);
}
