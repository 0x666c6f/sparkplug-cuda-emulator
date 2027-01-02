// SPDX-License-Identifier: Apache-2.0
// Generic and .local prefetch and prefetchu.L1, the 8 spellings ptxas 13.5 takes for sm_121a that are not
// prefetch.global: one spelling on one address kind per process, 32 threads. The same source runs on a GB10 (nvcc
// -std=c++17 -arch=sm_121a probe.cu) and on the emulator (translated inline PTX). It prints the error and whether the
// stores of the kernel before and after the prefetch all landed.
// probe SPELLING ADDRESS, SPELLING 0-7, ADDRESS global|shared|local|null|unmapped; for the .local spellings 6 and 7,
// local (offset 16 + 4 * thread), zero (offset 0) or far (offset 0x7ffff000).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

__device__ unsigned g_word[64];

template <int S>
__device__ void one(const void* p, unsigned long long local_offset) {
  if (S == 0) asm volatile("prefetch.L1 [%0];" :: "l"(p) : "memory");
  if (S == 1) asm volatile("prefetch.L2 [%0];" :: "l"(p) : "memory");
  if (S == 2) asm volatile("prefetch.L2::evict_last [%0];" :: "l"(p) : "memory");
  if (S == 3) asm volatile("prefetch.L2::evict_normal [%0];" :: "l"(p) : "memory");
  if (S == 4) asm volatile("prefetch.L1::32B.valid_addr [%0];" :: "l"(p) : "memory");
  if (S == 5) asm volatile("prefetchu.L1 [%0];" :: "l"(p) : "memory");
  if (S == 6) asm volatile("prefetch.local.L1 [%0];" :: "l"(local_offset) : "memory");
  if (S == 7) asm volatile("prefetch.local.L2 [%0];" :: "l"(local_offset) : "memory");
}

template <int S>
__global__ void probe(int kind, unsigned* out) {
  __shared__ unsigned s_word[64];
  volatile unsigned l_word[64];
  s_word[threadIdx.x] = threadIdx.x;
  l_word[threadIdx.x % 64] = threadIdx.x;
  const void* p = nullptr;
  unsigned long long local_offset = 0;
  if (kind == 0) p = &g_word[threadIdx.x];
#ifndef __CUDACC__
  // The emulator knows a global address once it is bound, as every inline PTX test binds its global memory.
  emu::ptx::Region global(emu::ptx::Space::global, g_word, sizeof g_word);
#endif
  if (kind == 1) p = &s_word[threadIdx.x];
  if (kind == 2) p = const_cast<unsigned*>(&l_word[threadIdx.x % 64]);
  if (kind == 4) p = reinterpret_cast<const void*>(0x0000700000000000ull + threadIdx.x * 64);
  if (S >= 6) {
    if (kind == 2) local_offset = 16 + 4 * threadIdx.x;  // inside the thread's local window
    if (kind == 6) local_offset = 0x7ffff000ull;
  }
  out[threadIdx.x] = 0xa0000000u | threadIdx.x;
  one<S>(p, local_offset);
  out[32 + threadIdx.x] = 0xb0000000u | (l_word[threadIdx.x % 64] + s_word[threadIdx.x]);
}

typedef void (*Kernel)(int, unsigned*);
static const Kernel kKernels[] = {probe<0>, probe<1>, probe<2>, probe<3>, probe<4>, probe<5>, probe<6>, probe<7>};
static const char* const kSpellings[] = {"prefetch.L1", "prefetch.L2", "prefetch.L2::evict_last",
                                         "prefetch.L2::evict_normal", "prefetch.L1::32B.valid_addr", "prefetchu.L1",
                                         "prefetch.local.L1", "prefetch.local.L2"};
static const char* const kKinds[] = {"global", "shared", "local", "null", "unmapped", "zero", "far"};

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int s = std::atoi(argv[1]);
  int kind = -1;
  for (int k = 0; k < 7; ++k)
    if (!std::strcmp(argv[2], kKinds[k])) kind = k;
  if (s < 0 || s > 7 || kind < 0) return 2;
  unsigned host[64] = {};
  int error = 0;
#ifdef __CUDACC__
  unsigned* out = nullptr;
  cudaMalloc(&out, sizeof host);
  cudaMemset(out, 0, sizeof host);
  kKernels[s]<<<1, 32>>>(kind, out);
  const cudaError_t launched = cudaGetLastError();
  const cudaError_t done = cudaDeviceSynchronize();
  error = launched != cudaSuccess ? int(launched) : int(done);
  if (cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) std::memset(host, 0, sizeof host);
#else
  alignas(128) static thread_local uint32_t storage[1024];
  emu::shared_region(storage, sizeof storage);
  emu::run_grid(1, 32, 0, [&] { kKernels[s](kind, host); });
#endif
  int stores_ok = 1;
  for (int i = 0; i < 32; ++i)
    stores_ok &= host[i] == (0xa0000000u | i) && host[32 + i] == (0xb0000000u | (2u * i));
  std::printf("spelling=%s address=%s error=%d stores=%d\n", kSpellings[s], kKinds[kind], error, stores_ok);
  return 0;
}
