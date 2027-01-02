// SPDX-License-Identifier: Apache-2.0
// cvt from FP32 to FP16 in the four rounding modes, with and without .ftz and .sat.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
constexpr U cols = 16;

__global__ void half_sat(const U* in, unsigned short* out, U n) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x;
  memcpy(&x, in + i, 4);
  unsigned short* o = out + size_t(i) * cols;
  { unsigned short v; asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[0] = v; }
  { unsigned short v; asm volatile("cvt.rn.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[1] = v; }
  { unsigned short v; asm volatile("cvt.rn.ftz.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[2] = v; }
  { unsigned short v; asm volatile("cvt.rn.ftz.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[3] = v; }
  { unsigned short v; asm volatile("cvt.rz.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[4] = v; }
  { unsigned short v; asm volatile("cvt.rz.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[5] = v; }
  { unsigned short v; asm volatile("cvt.rz.ftz.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[6] = v; }
  { unsigned short v; asm volatile("cvt.rz.ftz.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[7] = v; }
  { unsigned short v; asm volatile("cvt.rm.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[8] = v; }
  { unsigned short v; asm volatile("cvt.rm.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[9] = v; }
  { unsigned short v; asm volatile("cvt.rm.ftz.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[10] = v; }
  { unsigned short v; asm volatile("cvt.rm.ftz.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[11] = v; }
  { unsigned short v; asm volatile("cvt.rp.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[12] = v; }
  { unsigned short v; asm volatile("cvt.rp.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[13] = v; }
  { unsigned short v; asm volatile("cvt.rp.ftz.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[14] = v; }
  { unsigned short v; asm volatile("cvt.rp.ftz.sat.f16.f32 %0, %1;" : "=h"(v) : "f"(x)); o[15] = v; }
}

static U step(U& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

// Every FP32 high half with four low parts, then 512 words around 1, 0, the FP16 subnormal and normal limits and their halves.
static std::vector<U> inputs() {
  std::vector<U> in;
  U seed = 0x5a7f16u;
  for (U hi = 0; hi < 65536; ++hi) {
    const U r = step(seed);
    for (U low : {0u, 1u, 0xffffu, r & 0xffffu}) in.push_back(hi << 16 | low);
  }
  for (U b : {0x3f800000u, 0x3f000000u, 0x00000000u, 0x33800000u, 0x33000000u, 0x38800000u, 0x387fc000u, 0x477fe000u, 0x477ff000u})
    for (U sign : {0u, 0x80000000u})
      for (int d = -256; d < 256; ++d) in.push_back((b | sign) + U(d));
  return in;
}

static void check(int ok) { if (!ok) { fprintf(stderr, "failed\n"); exit(2); } }

#ifndef __CUDACC__
alignas(128) static thread_local U scratch[2048];
#endif

int main(int argc, char** argv) {
  check(argc == 2);
  const std::vector<U> in = inputs();
  const U n = U(in.size());
  std::vector<unsigned short> out(size_t(n) * cols);
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  printf("%s sm_%d%d runtime %d\n", prop.name, prop.major, prop.minor, CUDART_VERSION);
  if (!strstr(prop.name, "GB10") || prop.major != 12 || prop.minor != 1) return 5;
  U* x;
  unsigned short* y;
  check(cudaMalloc(&x, in.size() * 4) == cudaSuccess && cudaMalloc(&y, out.size() * 2) == cudaSuccess);
  check(cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
  check(cudaMemset(y, 0xca, out.size() * 2) == cudaSuccess);
  half_sat<<<(n + 255) / 256, 256>>>(x, y, n);
  check(cudaGetLastError() == cudaSuccess);
  check(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid((n + 255) / 256, 256, 0, [&] { half_sat(in.data(), out.data(), n); });
#endif
  FILE* f = fopen(argv[1], "wb");
  check(f && fwrite(in.data(), 4, in.size(), f) == in.size() && fwrite(out.data(), 2, out.size(), f) == out.size() && fclose(f) == 0);
  return 0;
}
