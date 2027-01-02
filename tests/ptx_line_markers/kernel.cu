// SPDX-License-Identifier: Apache-2.0
// Lines and file names that __builtin_LINE and __builtin_FILE give in a kernel, as cuda::std::source_location uses them.
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif
#include <sysasm.h>

struct Where {
  unsigned line[6];
  char file[2][64];
};

__device__ void name(char* to, const char* from) {
  const char* base = from;
  for (const char* p = from; *p; ++p)
    if (*p == '/') base = p + 1;
  int i = 0;
  for (; base[i] && i < 63; ++i) to[i] = base[i];
  to[i] = 0;
}

__global__ void where(Where* w) {
  w->line[0] = __builtin_LINE();
  unsigned d;
  asm volatile("add.u32 %0, %1, %2;"
               : "=r"(d)
               : "r"(w->line[0]),
                 "r"(1u)); w->line[1] = __builtin_LINE();
  w->line[2] = sys_add(d, 1, w->line + 3) ? __builtin_LINE() : 0;
  w->line[5] = __LINE__;
  name(w->file[0], __builtin_FILE());
  name(w->file[1], __FILE__);
}

#ifndef __CUDACC__
alignas(128) static thread_local unsigned scratch[2048];
#endif

int main(int argc, char** argv) {
  Where host{};
#ifdef __CUDACC__
  Where* w;
  if (cudaMalloc(&w, sizeof host) != cudaSuccess) return 2;
  where<<<1, 1>>>(w);
  if (cudaMemcpy(&host, w, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(1, 1, 0, [&] { where(&host); });
#endif
  for (unsigned v : host.line) printf("%u ", v);
  printf("%s %s\n", host.file[0], host.file[1]);
  return argc == 1 ? 0 : 4;
}
