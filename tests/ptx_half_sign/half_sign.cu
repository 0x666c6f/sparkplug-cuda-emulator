// SPDX-License-Identifier: Apache-2.0
// abs and neg on FP16 and BF16 registers, scalar and paired, for all 65,536 words in each lane.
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
using H = unsigned short;
constexpr U rows = 65536, cols = 12;

#define ONE(OP, J) { H v; asm volatile(OP " %0, %1;" : "=h"(v) : "h"(x)); o[J] = v; }
#define TWO(OP, J) { U v; asm volatile(OP " %0, %1;" : "=r"(v) : "r"(pair)); o[J] = v; }

__global__ void half_sign(U* out) {
  const U i = blockIdx.x * blockDim.x + threadIdx.x;
  const H x = H(i);
  // The high lane walks the same words in another order: 40503 is odd, so i -> 40503 i + 12345 is a permutation.
  const U pair = U(x) | U(H(40503u * i + 12345u)) << 16;
  U* o = out + cols * i;
  ONE("abs.f16", 0) ONE("abs.ftz.f16", 1) ONE("neg.f16", 2) ONE("neg.ftz.f16", 3) ONE("abs.bf16", 4) ONE("neg.bf16", 5)
  TWO("abs.f16x2", 6) TWO("abs.ftz.f16x2", 7) TWO("neg.f16x2", 8) TWO("neg.ftz.f16x2", 9) TWO("abs.bf16x2", 10) TWO("neg.bf16x2", 11)
}

static void check(int ok) { if (!ok) { fprintf(stderr, "failed\n"); exit(2); } }

#ifndef __CUDACC__
alignas(128) static thread_local U scratch[2048];
#endif

int main(int argc, char** argv) {
  check(argc == 2);
  std::vector<U> out(size_t(rows) * cols);
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  printf("%s sm_%d%d runtime %d\n", prop.name, prop.major, prop.minor, CUDART_VERSION);
  if (!strstr(prop.name, "GB10") || prop.major != 12 || prop.minor != 1) return 5;
  U* y;
  check(cudaMalloc(&y, out.size() * 4) == cudaSuccess);
  check(cudaMemset(y, 0xca, out.size() * 4) == cudaSuccess);
  half_sign<<<rows / 256, 256>>>(y);
  check(cudaGetLastError() == cudaSuccess);
  check(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(rows / 256, 256, 0, [&] { half_sign(out.data()); });
#endif
  FILE* f = fopen(argv[1], "wb");
  check(f && fwrite(out.data(), 4, out.size(), f) == out.size() && fclose(f) == 0);
  return 0;
}
