// SPDX-License-Identifier: Apache-2.0
// One lane of warp 0 waits in a loop for a word that a lane of warp 1 sets, by eight forms of inline PTX that a wait uses: ordered loads of global
// and shared memory, and atomics that change nothing. On a GB10 each ends with out = 42. In the emulator a lane that loads the same word again and
// again has to give the other warps their turn (emu::polled), or warp 1 never runs. spin FORM [never]: with "never" nobody sets the word.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cuda_runtime.h>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"
#endif

template <int Form> __device__ unsigned long long look(unsigned* g, unsigned long long* g64, unsigned* s) {
  unsigned v = 0; unsigned long long w = 0;
  const unsigned sh = unsigned(__cvta_generic_to_shared(s));
  if (Form == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g) : "memory");
  if (Form == 1) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g) : "memory");
  if (Form == 2) asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(w) : "l"(g64) : "memory");
  if (Form == 3) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(sh) : "memory");
  if (Form == 4) asm volatile("atom.global.or.b32 %0, [%1], %2;" : "=r"(v) : "l"(g), "r"(0u) : "memory");
  if (Form == 5) asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(v) : "l"(g), "r"(0u) : "memory");
  if (Form == 6) asm volatile("atom.global.cas.b32 %0, [%1], %2, %3;" : "=r"(v) : "l"(g), "r"(1u), "r"(1u) : "memory");
  if (Form == 7) asm volatile("atom.shared.max.u32 %0, [%1], %2;" : "=r"(v) : "r"(sh), "r"(0u) : "memory");
  return v | w;
}
template <int Form> __global__ void wait(unsigned* g, unsigned long long* g64, unsigned* data, unsigned* out, int never) {
  __shared__ unsigned s;
  if (threadIdx.x == 0) s = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    while (!look<Form>(g, g64, &s)) {}   // no __nanosleep: the plain loop of a wait
    out[0] = data[0] + 1;
  }
  if (threadIdx.x == 32 && !never) {
    data[0] = 41;
    __threadfence();
    if (Form == 2) asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(g64), "l"(1ull) : "memory");
    else if (Form == 3 || Form == 7) atomicExch(&s, 1u);
    else asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(g), "r"(1u) : "memory");
  }
}
using Kernel = void (*)(unsigned*, unsigned long long*, unsigned*, unsigned*, int);
static const Kernel kernels[] = {wait<0>, wait<1>, wait<2>, wait<3>, wait<4>, wait<5>, wait<6>, wait<7>};

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const int form = atoi(argv[1]), never = argc > 2 && !strcmp(argv[2], "never");
  if (form < 0 || form > 7) return 2;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536]; emu::shared_region(region, sizeof region);
#endif
  unsigned* m; if (cudaMalloc(&m, 64) || cudaMemset(m, 0, 64)) return 3;
  unsigned long long* g64 = reinterpret_cast<unsigned long long*>(m + 4);
#ifndef CUDA_EMU_NVCC
  kernels[form]<<<1, 64>>>(m, g64, m + 8, m + 9, never);
  if (cudaDeviceSynchronize()) return 4;
#else
  emu::run_grid({1}, {64}, 0, [&] { kernels[form](m, g64, m + 8, m + 9, never); });
#endif
  unsigned out = 0; if (cudaMemcpy(&out, m + 9, 4, cudaMemcpyDeviceToHost)) return 5;
  printf("%u\n", out);
  return 0;
}
