// SPDX-License-Identifier: Apache-2.0
// abs, neg, copysign and testp on FP32 and FP64 registers. The same file runs on a GB10 and, translated, on the emulator.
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
using L = uint64_t;
constexpr U rows = 1u << 18;  // 65,536 high halves times four low patterns
constexpr U cols = 16;        // words per row, below

__device__ inline double as_double(L w) { double d; memcpy(&d, &w, 8); return d; }
__device__ inline L as_word(double d) { L w; memcpy(&w, &d, 8); return w; }

#define TEST(OP, T, K, X, BIT) \
  asm volatile("{ .reg .pred q; testp." OP "." T " q, %1; selp.u32 %0, 1, 0, q; }" : "=r"(t) : K(X)); mask |= t << BIT;

__global__ void sign_ops(const U* input, U* output) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const U* p = input + 6 * i;
  U* out = output + cols * i;
  float x = __uint_as_float(p[0]), s = __uint_as_float(p[1]), r;
  double y = as_double(L(p[2]) | L(p[3]) << 32), z = as_double(L(p[4]) | L(p[5]) << 32), e;
  asm volatile("abs.f32 %0, %1;" : "=f"(r) : "f"(x)); out[0] = __float_as_uint(r);
  asm volatile("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); out[1] = __float_as_uint(r);
  asm volatile("neg.f32 %0, %1;" : "=f"(r) : "f"(x)); out[2] = __float_as_uint(r);
  asm volatile("neg.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); out[3] = __float_as_uint(r);
  asm volatile("copysign.f32 %0, %1, %2;" : "=f"(r) : "f"(s), "f"(x)); out[4] = __float_as_uint(r);
  asm volatile("abs.f64 %0, %1;" : "=d"(e) : "d"(y)); L w = as_word(e); out[5] = U(w); out[6] = U(w >> 32);
  asm volatile("neg.f64 %0, %1;" : "=d"(e) : "d"(y)); w = as_word(e); out[7] = U(w); out[8] = U(w >> 32);
  asm volatile("copysign.f64 %0, %1, %2;" : "=d"(e) : "d"(z), "d"(y)); w = as_word(e); out[9] = U(w); out[10] = U(w >> 32);
  U mask = 0, t;
  TEST("finite", "f32", "f", x, 0) TEST("infinite", "f32", "f", x, 1) TEST("number", "f32", "f", x, 2)
  TEST("notanumber", "f32", "f", x, 3) TEST("normal", "f32", "f", x, 4) TEST("subnormal", "f32", "f", x, 5)
  TEST("finite", "f64", "d", y, 8) TEST("infinite", "f64", "d", y, 9) TEST("number", "f64", "d", y, 10)
  TEST("notanumber", "f64", "d", y, 11) TEST("normal", "f64", "d", y, 12) TEST("subnormal", "f64", "d", y, 13)
  out[11] = mask;
  out[12] = p[0]; out[13] = p[1]; out[14] = p[2]; out[15] = p[3];
}

static U step(U& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// Every sign, exponent and top of the fraction with four low parts, the sign donors from a disjoint stream.
static std::vector<U> inputs() {
  std::vector<U> in(6 * rows);
  U seed = 0x5eed1e55u;
  for (U i = 0; i < rows; ++i) {
    U* p = in.data() + 6 * i;
    const U hi = i >> 2, part = i & 3, r = step(seed);
    const U low16[] = {0u, 1u, 0xffffu, r & 0xffffu};
    p[0] = hi << 16 | low16[part];
    p[1] = step(seed);
    const U low32[] = {0u, 1u, ~0u, step(seed)};
    p[2] = low32[part];
    p[3] = hi << 16 | (part == 2 ? 0xffffu : part == 3 ? (r >> 16) : part);
    p[4] = step(seed);
    p[5] = step(seed);
  }
  return in;
}

#ifndef __CUDACC__
alignas(128) static thread_local U scratch[2048];
#endif

static void check(int ok) {
  if (!ok) { fprintf(stderr, "failed\n"); exit(2); }
}

int main(int argc, char** argv) {
  check(argc == 2);
  const std::vector<U> in = inputs();
  std::vector<U> out(size_t(cols) * rows);
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  printf("%s sm_%d%d runtime %d\n", prop.name, prop.major, prop.minor, CUDART_VERSION);
  if (!strstr(prop.name, "GB10") || prop.major != 12 || prop.minor != 1) return 5;
  U *x, *y;
  check(cudaMalloc(&x, in.size() * 4) == cudaSuccess);
  check(cudaMalloc(&y, out.size() * 4) == cudaSuccess);
  check(cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
  check(cudaMemset(y, 0xca, out.size() * 4) == cudaSuccess);
  sign_ops<<<rows / 256, 256>>>(x, y);
  check(cudaGetLastError() == cudaSuccess);
  check(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(rows / 256, 256, 0, [&] { sign_ops(in.data(), out.data()); });
#endif
  FILE* f = fopen(argv[1], "wb");
  check(f && fwrite(out.data(), 4, out.size(), f) == out.size() && fclose(f) == 0);
  return 0;
}
