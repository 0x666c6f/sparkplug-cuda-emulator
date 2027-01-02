// SPDX-License-Identifier: Apache-2.0
// ldu: loads of read-only data from an address that is the same in every lane that runs them. One source for nvcc, where each is inline PTX, and for the emulator, where it is
// emu::uniform_load at a site of its own, as tools/inline_ptx.py would make it. ldu SCENARIO OUT: 10 forms, one block of each, 64 bytes per thread.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"
#endif
constexpr unsigned kForms = 10, kThreads = 48, kSlot = 64, kWeights = 4096;

#ifdef CUDA_EMU_NVCC
#define SITE [] { static char here; return static_cast<const void*>(&here); }()
#define ONE(T, N, p) ([&] { T v_; emu::uniform_load<N>(&v_, (p), SITE); return v_; }())
#define U8(p) uint32_t(ONE(uint8_t, 1, p))
#define U16(p) ONE(uint16_t, 2, p)
#define U32(p) ONE(uint32_t, 4, p)
#define U64(p) ONE(uint64_t, 8, p)
#define F32(p) ONE(float, 4, p)
#define F64(p) ONE(double, 8, p)
#define V2U32(p) ONE(uint2, 8, p)
#define V4U32(p) ONE(uint4, 16, p)
#define V2U64(p) ONE(ulonglong2, 16, p)
#define GU32(p) ONE(uint32_t, 4, p)
#else
#define U8(p) ([&] { uint32_t r; asm volatile("ldu.global.u8 %0, [%1];" : "=r"(r) : "l"(p)); return r; }())
#define U16(p) ([&] { unsigned short r; asm volatile("ldu.global.u16 %0, [%1];" : "=h"(r) : "l"(p)); return r; }())
#define U32(p) ([&] { uint32_t r; asm volatile("ldu.global.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }())
#define U64(p) ([&] { uint64_t r; asm volatile("ldu.global.u64 %0, [%1];" : "=l"(r) : "l"(p)); return r; }())
#define F32(p) ([&] { float r; asm volatile("ldu.global.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }())
#define F64(p) ([&] { double r; asm volatile("ldu.global.f64 %0, [%1];" : "=d"(r) : "l"(p)); return r; }())
#define V2U32(p) ([&] { uint2 r; asm volatile("ldu.global.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }())
#define V4U32(p) ([&] { uint4 r; asm volatile("ldu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }())
#define V2U64(p) ([&] { ulonglong2 r; asm volatile("ldu.global.v2.u64 {%0, %1}, [%2];" : "=l"(r.x), "=l"(r.y) : "l"(p)); return r; }())
#define GU32(p) ([&] { uint32_t r; asm volatile("ldu.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }())
#endif
/* Form f from p into o: each expansion is a site of its own, as each asm statement is. */
#define LOAD(f, p, o)                                                                  \
  switch (f) {                                                                         \
    case 0: { uint32_t r = U8(p); memcpy(o, &r, 4); } break;                          \
    case 1: { unsigned short r = U16(p); memcpy(o, &r, 2); } break;                   \
    case 2: { uint32_t r = U32(p); memcpy(o, &r, 4); } break;                         \
    case 3: { uint64_t r = U64(p); memcpy(o, &r, 8); } break;                         \
    case 4: { float r = F32(p); memcpy(o, &r, 4); } break;                            \
    case 5: { double r = F64(p); memcpy(o, &r, 8); } break;                           \
    case 6: { uint2 r = V2U32(p); memcpy(o, &r, 8); } break;                          \
    case 7: { uint4 r = V4U32(p); memcpy(o, &r, 16); } break;                         \
    case 8: { ulonglong2 r = V2U64(p); memcpy(o, &r, 16); } break;                    \
    case 9: { uint32_t r = GU32(p); memcpy(o, &r, 4); } break;                        \
  }

/* Scenarios that a GB10 runs and the emulator must match:
 * 0 every lane at one address; 1 the two halves of a warp in two branches, each at an address of its own; 2 lanes that went apart and met again, at one address;
 * 3 a warp of 32 and one of 16 (48 threads), each at its own address; 4 a loop of four, a new address in each turn.
 * Controls that only the emulator runs, which must stop: 5 each lane at its own address; 6 the halves at two addresses at one site; 7 memory that is no weight. */
__global__ void kernel(unsigned scenario, const unsigned char* w, unsigned char* scratch, unsigned char* out) {
  const unsigned f = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
  unsigned char* o = out + (size_t(f) * kThreads + t) * kSlot;
  const unsigned char* a = w + 256 * f;   // 16 places of 16 bytes for each form
  if (scenario == 0) { LOAD(f, a, o); }
  if (scenario == 1) {
    if (lane < 16) { LOAD(f, a + 16, o); } else { LOAD(f, a + 32, o); }
  }
  if (scenario == 2) {
    unsigned k = lane;
    if (lane & 1) k = k * 3 + 1; else k = k / 2;
    o[63] = (unsigned char)k;
    LOAD(f, a + 48, o);
  }
  if (scenario == 3) { LOAD(f, a + 64 + 16 * warp, o); }
  if (scenario == 4)
    for (unsigned i = 0; i < 4; ++i) { LOAD(f, a + 96 + 16 * i, o + 16 * i); }
  if (scenario == 5) { LOAD(f, a + 16 * (lane % 16), o); }
  if (scenario == 6) {
    const unsigned char* p = lane < 16 ? a + 16 : a + 32;
    LOAD(f, p, o);
  }
  if (scenario == 7) {
    scratch[t] = (unsigned char)t;
    LOAD(f, scratch, o);
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const unsigned scenario = unsigned(atoi(argv[1])), threads = scenario == 3 ? 48 : 32;
  static unsigned char host[kWeights], got[kForms * kThreads * kSlot];
  for (unsigned i = 0; i < kWeights; ++i) {
    uint32_t x = (i + 1) * 0x9E3779B9u; x ^= x >> 15;
    host[i] = (unsigned char)(x >> 24);
  }
  unsigned char *w, *scratch, *out;
  if (cudaMalloc(&w, kWeights) || cudaMalloc(&scratch, 256) || cudaMalloc(&out, sizeof got) || cudaMemcpy(w, host, kWeights, cudaMemcpyHostToDevice) ||
      cudaMemset(out, 0xA5, sizeof got) || cudaMemset(scratch, 0, 256)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
  emu::weights(w, kWeights);
  emu::run_grid(dim3(kForms), dim3(threads), 0, [&] { kernel(scenario, w, scratch, out); });
  emu::weights(nullptr, 0);
#else
  kernel<<<kForms, threads>>>(scenario, w, scratch, out);
#endif
  if (cudaDeviceSynchronize() || cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost)) return 5;
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(got, 1, sizeof got, file) == sizeof got && !fclose(file) ? 0 : 6;
}
