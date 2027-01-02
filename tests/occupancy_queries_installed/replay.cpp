// SPDX-License-Identifier: Apache-2.0
// The occupancy queries of program.cu (gate 2330) and of gate 2300's activeflags rows against the installed emulator, line for line.
// --wrong asks each with one block more: the check must see it.
#include <cuda_runtime.h>
#include <block_occupancy.h>
#include <last_error.h>  // cudaGetLastError, which the installed C API does not export yet

#include <cstdio>
#include <cstring>
#include <initializer_list>

template <int N> void k(int*) {}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

int main(int argc, char** argv) {
  const int wrong = argc > 1 && !std::strcmp(argv[1], "--wrong") ? 1 : 0;
  // The kernels have the profile of the captured ones: few registers, no static shared memory, the default dynamic limit.
  const emu::EmptyKernelOccupancyBinding p0((const void*)&k<0>), p1((const void*)&k<1>);
  for (int blocks : {-1, 0, 1, 2, 3, 5, 7, 8, 11, 12, 16, 23, 24, 25}) for (int t : {-1, 0, 1, 32, 64, 65, 96, 256, 500, 1024, 1025}) {
    size_t s = 5; const int e = cudaOccupancyAvailableDynamicSMemPerBlock(&s, k<0>, blocks + wrong, t); const int l = cudaGetLastError();
    printf("available %d %d: %zu, error %d, last %d\n", blocks, t, s, e, l);
  }
  for (unsigned flags : {0u, 1u, 2u, 3u, 0x80000000u})
    for (int t : {0, 1, 32, 256, 1024, 1025}) for (size_t b : {size_t(0), size_t(1000), size_t(49152), size_t(49153)}) {
      int n = -5; const int e = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, k<0>, t + wrong * 32, b, flags); const int l = cudaGetLastError();
      printf("activeflags %u %d %zu: %d, error %d, last %d\n", flags, t, b, n, e, l);
    }
  size_t s = 5; int n = -5;
  LAST("available null function", cudaOccupancyAvailableDynamicSMemPerBlock(&s, (const void*)nullptr, 1 + wrong * 30, 32));
  printf("available outputs %zu\n", s);
  LAST("active null function", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (const void*)nullptr, 32, 0));
  LAST("activeflags null function", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, (const void*)nullptr, 32, 0, 1));
  printf("active outputs %d\n", n);
  LAST("activeflags null", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags((int*)nullptr, k<0>, 32, 0, 0));
  const auto fail = [&] { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k<1>, 0 + wrong * 32, 0); };
  fail(); LAST("then available", cudaOccupancyAvailableDynamicSMemPerBlock(&s, k<1>, 1, 32));
  fail(); LAST("then active", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k<1>, 32, 0));
  fail(); LAST("then activeflags", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, k<1>, 32, 0, 1));
  printf("then outputs %zu %d\n", s, n);
}
