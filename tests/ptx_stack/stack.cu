// SPDX-License-Identifier: Apache-2.0
// stacksave, stackrestore and alloca of inline PTX: what PTX ISA 9.5 (9.7.19) defines, as properties that do not depend
// on where a stack lies. 32 threads, each with its own memory. One source for nvcc and for the emulator (README.md).
//   stack          one line for each property, with the count of threads for which it holds
//   stack stop N   a case that a GB10 ends with error 700 or that PTX leaves undefined
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#ifdef CUDA_EMU_NVCC
static char shared_memory[4096];
#define LAUNCH(kernel, grid, block, ...) emu::shared_region(shared_memory, sizeof shared_memory), emu::run_grid(dim3(grid), dim3(block), 0, [=] { kernel(__VA_ARGS__); })
#else
#define LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif
typedef unsigned long long L;
constexpr int kProperties = 24;

__device__ inline L save() { L s; asm volatile("stacksave.u64 %0;" : "=l"(s) :: "memory"); return s; }
__device__ inline void restore(L s) { asm volatile("stackrestore.u64 %0;" :: "l"(s) : "memory"); }
__device__ inline void put(L p, L v) { asm volatile("st.local.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ inline L get(L p) { L v; asm volatile("ld.local.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }

// A function that takes memory with alloca and gives it back with stackrestore
__device__ __noinline__ L callee(L v, unsigned* fine) {
  L p;
  const L s = save();
  asm volatile("alloca.u64 %0, 40;" : "=l"(p) :: "memory");
  put(p, v), put(p + 32, ~v);
  *fine = get(p) == v && get(p + 32) == ~v && p % 8 == 0 && p + 40 <= s;
  restore(s);
  return p;
}

__global__ void properties(unsigned* count, L n) {
  const unsigned t = threadIdx.x;
  unsigned ok[kProperties] = {};
  L p[8], s0, s1, s2;
  unsigned w0, w1, q;
  // 0-6: alignment of each, at or below the stack pointer before it, with its size
  s0 = save();
  asm volatile("alloca.u64 %0, 24;" : "=l"(p[0]) :: "memory");
  asm volatile("alloca.u64 %0, 3, 1;" : "=l"(p[1]) :: "memory");
  asm volatile("alloca.u64 %0, 100, 64;" : "=l"(p[2]) :: "memory");
  asm volatile("alloca.u64 %0, %1, 16;" : "=l"(p[3]) : "l"(n) : "memory");
  asm volatile("alloca.u64 %0, 8, 256;" : "=l"(p[4]) :: "memory");
  asm volatile("alloca.u64 %0, 0;" : "=l"(p[5]) :: "memory");
  asm volatile("alloca.u64 %0, 12, 4;" : "=l"(p[6]) :: "memory");
  ok[0] = p[0] % 8 == 0 && p[0] + 24 <= s0;
  ok[1] = p[1] % 8 == 0 && p[1] + 3 <= p[0];
  ok[2] = p[2] % 64 == 0 && p[2] + 100 <= p[1];
  ok[3] = p[3] % 16 == 0 && p[3] + n <= p[2];
  ok[4] = p[4] % 256 == 0 && p[4] + 8 <= p[3];
  ok[5] = p[5] % 8 == 0 && p[5] <= p[4];
  ok[6] = p[6] % 8 == 0 && p[6] + 12 <= p[5];
  // 7: what each holds stays its own, also from other threads
  for (int i = 0; i < 7; i++) if (i != 5) put(p[i], 0x100000000ull * t + i);
  __syncwarp();
  ok[7] = 1;
  for (int i = 0; i < 7; i++) if (i != 5) ok[7] &= get(p[i]) == 0x100000000ull * t + i;
  // 9-11: the generic address is local memory, and the same bytes
  L g;
  unsigned local;
  g = (L)(uintptr_t)__cvta_local_to_generic(size_t(p[2]));
  asm volatile("{ .reg .pred b; isspacep.local b, %1; selp.u32 %0, 1, 0, b; }" : "=r"(local) : "l"(g));
  ok[9] = local;
  *(volatile L*)g = 0xfeedull + t;
  ok[10] = get(p[2]) == 0xfeedull + t;
  ok[11] = __isLocal((void*)g);
  // 12-13: after stackrestore an alloca is at or below the saved pointer; the last one takes the place of the first
  s1 = save();
  restore(s0);
  asm volatile("alloca.u64 %0, 24;" : "=l"(p[7]) :: "memory");
  ok[12] = p[7] + 24 <= s0 && p[7] % 8 == 0;
  ok[13] = p[7] == p[0];
  s2 = save();
  ok[14] = s2 <= s0 && s1 <= s0;
  // 15-17: the 32-bit forms name the same places
  asm volatile("stacksave.u32 %0;" : "=r"(w0));
  ok[15] = w0 == unsigned(s2);
  asm volatile("alloca.u32 %0, 16;" : "=r"(q) :: "memory");
  asm volatile("st.local.u32 [%0], %1;" :: "r"(q), "r"(0xabc0u + t) : "memory");
  asm volatile("ld.local.u32 %0, [%1];" : "=r"(w1) : "r"(q) : "memory");
  ok[16] = w1 == 0xabc0u + t && q % 8 == 0;
  asm volatile("stackrestore.u32 %0;" :: "r"(w0) : "memory");
  asm volatile("stacksave.u32 %0;" : "=r"(w1));
  ok[17] = w1 == w0;
  // 18-20: a function that gives back what it took leaves the stack pointer as it was
  const L before = save();
  unsigned fine1 = 0, fine2 = 0;
  const L a = callee(t, &fine1);
  const L after = save();
  const L b = callee(~L(t), &fine2);
  ok[18] = fine1 && fine2;
  ok[19] = after == before;
  ok[20] = a == b;
  // 21: many in a loop, each restored
  ok[21] = 1;
  for (int i = 0; i < 100; i++) {
    const L s = save();
    L r;
    asm volatile("alloca.u64 %0, 256, 32;" : "=l"(r) :: "memory");
    put(r + 248, i);
    ok[21] &= get(r + 248) == L(i) && r % 32 == 0;
    restore(s);
    ok[21] &= save() == s;
  }
  ok[8] = 1;  // the ones with bytes are all others
  for (int i = 0; i < 7; i++)
    for (int j = 0; j < i; j++) ok[8] &= i == 5 || j == 5 || p[i] != p[j];
  for (int i = 0; i < kProperties; i++) atomicAdd(count + i, ok[i]);
}

// 22-23: one of 512 bytes, whole, in a kernel of its own (a GB10 has 1024 bytes of stack for a thread)
__global__ void whole(unsigned* count) {
  const unsigned t = threadIdx.x;
  const L s3 = save();
  L big;
  asm volatile("alloca.u64 %0, 512;" : "=l"(big) :: "memory");
  for (int i = 0; i < 64; i++) put(big + 8 * i, i * 3 + t);
  unsigned ok = big + 512 <= s3 && big % 8 == 0;
  for (int i = 0; i < 64; i++) ok &= get(big + 8 * i) == L(i * 3 + t);
  restore(s3);
  atomicAdd(count + 22, ok);
  atomicAdd(count + 23, unsigned(save() == s3));
}

__global__ void stops(int c, unsigned* out, L n) {
  L p, s;
  if (c == 0) asm volatile("alloca.u64 %0, %1;" : "=l"(p) : "l"(n) : "memory");  // 2048: past the stack of a thread
  else if (c == 1) asm volatile("alloca.u64 %0, 8, 8388608;" : "=l"(p) :: "memory");
  else {
    asm volatile("stacksave.u64 %0;" : "=l"(s));
    asm volatile("stackrestore.u64 %0;" :: "l"(s + n) : "memory");  // a value that no stacksave gave
    asm volatile("alloca.u64 %0, 8;" : "=l"(p) :: "memory");
  }
  put(p, 7);
  out[threadIdx.x] = unsigned(get(p));
}

int main(int argc, char** argv) {
  unsigned* d;
  cudaMalloc(&d, 64 * sizeof(unsigned));
  cudaMemset(d, 0, 64 * sizeof(unsigned));
  if (argc > 2 && !strcmp(argv[1], "stop")) {
    const int c = atoi(argv[2]);
    LAUNCH(stops, 1, 32, c, d, L(c == 0 ? 2048 : 1 << 20));
    printf("stop %d: %d\n", c, int(cudaDeviceSynchronize()));
    return 0;
  }
  LAUNCH(properties, 1, 32, d, L(40));
  LAUNCH(whole, 1, 32, d);
  const int e = cudaDeviceSynchronize();
  unsigned h[kProperties];
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  printf("error %d\n", e);
  for (int i = 0; i < kProperties; i++) printf("property %d: %u of 32\n", i, h[i]);
}
