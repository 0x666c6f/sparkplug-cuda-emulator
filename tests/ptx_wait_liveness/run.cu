// SPDX-License-Identifier: Apache-2.0
// One lane waits for a word that another lane of the same block writes, with each PTX form below as its load. Built
// unchanged by nvcc for sm_121a (GB10) and by the emulator. Two orders: lane 0 waits for lane 1 of its own warp, and
// lane 32 (warp 1) waits for lane 0 (warp 0). "--never" waits for a word that nobody writes: a GB10 hangs there, the
// emulator has to stop with its diagnostic. Output: one line per form and order, "form order done value".
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __device__ __noinline__
#else
#include "emu/cuda_emu.h"
#include "emu/cuda_builtins.h"
#include "emu/ptx_inline.h"
#define HD inline
#endif

constexpr int kForms = 7;
static const char* const kNames[kForms] = {
    "ld.volatile.global.u32", "ld.volatile.global.v4.u32", "ld.volatile.global.u64",
    "atom.relaxed.gpu.global.or.b32", "atom.acquire.gpu.global.add.u64",
    "atom.relaxed.gpu.global.cas.b32", "atom.acquire.gpu.global.cas.b64"};

// One read of the word at w by form f, as the waiting lane sees it.
HD uint64_t read_once(int f, uint64_t* w) {
  const uint64_t a = reinterpret_cast<uintptr_t>(w);
  uint32_t r = 0, x = 0, y = 0, z = 0, zero32 = 0, two32 = 2, one32 = 1;
  uint64_t d = 0, zero64 = 0, two64 = 2, one64 = 1;
  switch (f) {
    case 0: asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(r) : "l"(a) : "memory"); return r;
    case 1: asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r), "=r"(x), "=r"(y), "=r"(z) : "l"(a) : "memory"); return r + x + y + z;
    case 2: asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(d) : "l"(a) : "memory"); return d;
    case 3: asm volatile("atom.relaxed.gpu.global.or.b32 %0, [%1], %2;" : "=r"(r) : "l"(a), "r"(zero32) : "memory"); return r;
    case 4: asm volatile("atom.acquire.gpu.global.add.u64 %0, [%1], %2;" : "=l"(d) : "l"(a), "l"(zero64) : "memory"); return d;
    // Compares with 2, which is never there: the exchange fails and returns what it found.
    case 5: asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(r) : "l"(a), "r"(two32), "r"(one32) : "memory"); return r;
    default: asm volatile("atom.acquire.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(d) : "l"(a), "l"(two64), "l"(one64) : "memory"); return d;
  }
}

// words: 2 * kForms slots of 2 x u64 (16 bytes, for the v4 form). done: 2 * kForms results.
HD void lane(int never, uint64_t* words, uint64_t* done) {
  const unsigned t = threadIdx.x;
  for (int f = 0; f < kForms; ++f) {
    for (int order = 0; order < 2; ++order) {
      uint64_t* w = words + 2 * (2 * f + order);
      const unsigned waiter = order == 0 ? 0u : 32u, writer = order == 0 ? 1u : 0u;
      if (t == writer && !never) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(reinterpret_cast<uintptr_t>(w)), "r"(1u) : "memory");
      }
      if (t == waiter) {
        uint64_t v;
        do v = read_once(f, w); while (v != 1u);
        done[2 * f + order] = v;
      }
    }
  }
}

#ifdef __CUDACC__
__global__ void kernel(int never, uint64_t* words, uint64_t* done) { lane(never, words, done); }
#endif

int main(int argc, char** argv) {
  const int never = argc > 1 && !std::strcmp(argv[1], "--never");
  constexpr size_t kWords = 4 * kForms, kDone = 2 * kForms;
  uint64_t done[kDone] = {};
#ifdef __CUDACC__
  uint64_t *dw = nullptr, *dd = nullptr;
  if (cudaMalloc(&dw, kWords * 8) || cudaMalloc(&dd, kDone * 8)) return 3;
  cudaMemset(dw, 0, kWords * 8);
  cudaMemset(dd, 0, kDone * 8);
  kernel<<<1, 64>>>(never, dw, dd);
  if (cudaDeviceSynchronize() != cudaSuccess) return 4;
  cudaMemcpy(done, dd, sizeof done, cudaMemcpyDeviceToHost);
#else
  alignas(16) static uint8_t sh_guard[4096];
  emu::B.sm = sh_guard;
  emu::B.sm_cap = sizeof(sh_guard);
  alignas(16) static uint64_t words[kWords] = {};
  emu::run_grid(dim3(1), dim3(64), 0, [&]() { lane(never, words, done); });
#endif
  for (int f = 0; f < kForms; ++f)
    for (int order = 0; order < 2; ++order)
      std::printf("%s %s %s %llu\n", kNames[f], order == 0 ? "lane0_waits_lane1" : "warp1_waits_warp0",
                  done[2 * f + order] == 1u ? "done" : "missing", (unsigned long long)done[2 * f + order]);
  return 0;
}
