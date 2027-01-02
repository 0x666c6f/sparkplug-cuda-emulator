// SPDX-License-Identifier: Apache-2.0
// One thread runs every statement of comp.cu (generate.py); the records go to comp.bin. The input is bound as
// read-only (emu::weights), as .nc requires. Bytes 7168 on hold the float bit patterns of oracle.py.
// Usage: run [spare | live]
//   spare (emulator only): bad is a buffer of 0x3c bytes, so that a translator that runs slot 3 writes or reads there
//   instead of stopping the process (check.py's guard faults).
//   live (GB10 only): slot 3's load with a true guard instead, which the GB10 must stop; prints its error.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define COMP_NOINLINE __noinline__
#else
#include "cuda_builtins.h"
#include "ptx_inline.h"
#include "ptx_traps.h"
#define COMP_NOINLINE __attribute__((noinline))
#endif

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}

#include COMP

constexpr unsigned input_bytes = 8192, floats = 7168;
constexpr uint32_t f32[] = {0x7f800001u, 0x7fbfffffu, 0xffc00001u, 0x7fc00000u, 0x7f800000u,
                            0xff800000u, 0x80000000u, 0x00000001u, 0x807fffffu, 0x3f800000u};
constexpr uint64_t f64[] = {0x7ff0000000000001ull, 0x7ff7ffffffffffffull, 0xfff8000000000123ull,
                            0x7ff0000000000000ull, 0x8000000000000000ull, 0x0000000000000001ull,
                            0x800fffffffffffffull, 0xbff0000000000000ull};

__global__ void live(unsigned* out, unsigned one, unsigned long long bad) {
  unsigned v = 0;
  asm volatile("{ .reg .pred q; setp.ne.u32 q, %2, 0; @q ld.global.cg.u32 %0, [%1+64]; }"
               : "+r"(v) : "l"(bad - 64), "r"(one) : "memory");
  *out = v;
}

__global__ void run(const unsigned char* in, unsigned char* out, unsigned one, unsigned zero,
                    unsigned long long bad) {
  all_parts(in, out, one, zero, bad);
}

int main(int argc, char** argv) {
  const size_t out_bytes = size_t(spellings) * record;
  // Aligned as cudaMalloc's memory is, so that every access is aligned to its size.
  auto* in = static_cast<unsigned char*>(aligned_alloc(256, input_bytes));
  auto* out = static_cast<unsigned char*>(aligned_alloc(256, (out_bytes + 255) / 256 * 256));
  if (!in || !out) return 2;
  memset(out, 0xa5, out_bytes);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (unsigned i = 0; i < input_bytes; ++i) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    in[i] = uint8_t(z >> 24);
  }
  // Pairs of 32-bit patterns, then a 64-bit pattern, in turn.
  for (unsigned w = 0; w < (input_bytes - floats) / 8; ++w) {
    uint64_t v = w % 2 ? f64[(w / 2) % 8] : f32[(w / 2) % 10] | uint64_t(f32[(w / 2 + 3) % 10]) << 32;
    memcpy(in + floats + 8 * w, &v, 8);
  }
  unsigned long long bad = 0x100;  // an address of no space: a GB10 stops a kernel that uses it
#ifdef __CUDACC__
  if (argc > 1 && strcmp(argv[1], "live") == 0) {
    unsigned* d;
    if (cudaMalloc(&d, 4)) return 2;
    live<<<1, 1>>>(d, 1u, bad);
    const cudaError_t e = cudaDeviceSynchronize();
    printf("live: %s\n", cudaGetErrorName(e));
    return e == cudaSuccess ? 5 : 0;
  }
  if (argc > 1) return 4;
  unsigned char *din, *dout;
  if (cudaMalloc(&din, input_bytes) || cudaMalloc(&dout, out_bytes)) return 2;
  cudaMemcpy(din, in, input_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, out_bytes, cudaMemcpyHostToDevice);
  run<<<1, 1>>>(din, dout, 1u, 0u, bad);
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    return 2;
  }
  cudaMemcpy(out, dout, out_bytes, cudaMemcpyDeviceToHost);
#else
  alignas(256) static unsigned char spare[256];
  memset(spare, 0x3c, sizeof spare);
  if (argc > 1) bad = reinterpret_cast<uintptr_t>(spare);
  alignas(128) static thread_local uint32_t storage[1024];
  emu::shared_region(storage, sizeof storage);
  emu::weights(in, input_bytes);
  emu::run_grid(1, 1, 0, [&] { run(in, out, 1u, 0u, bad); });
#endif
  FILE* f = fopen("comp.bin", "wb");
  return !f || fwrite(out, 1, out_bytes, f) != out_bytes || fclose(f) ? 3 : 0;
}
