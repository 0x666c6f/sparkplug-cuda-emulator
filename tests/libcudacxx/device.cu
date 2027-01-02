// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU, with the libcu++ of the toolkit. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>
#include "cases.h"

template <class Case> __global__ void kernel(const Input* in, u64* out, u32 n) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = Case::answer(in[i]);
}
static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
int main(int argc, char** argv) {
  const u32 n = argc > 1 ? atoi(argv[1]) : 65536;
  std::vector<Input> in(n);
  std::vector<u64> out(n);
  for (u32 i = 0; i < n; ++i) in[i] = input(i);
  Input* din;
  u64* dout;
  ok(cudaMalloc(&din, n * sizeof *din)), ok(cudaMalloc(&dout, n * sizeof *dout));
  ok(cudaMemcpy(din, in.data(), n * sizeof *din, cudaMemcpyHostToDevice));
#define X(name)                                                                \
  kernel<Case_##name><<<(n + 255) / 256, 256>>>(din, dout, n);                 \
  ok(cudaGetLastError());                                                      \
  ok(cudaMemcpy(out.data(), dout, n * sizeof *dout, cudaMemcpyDeviceToHost));  \
  puts(#name), fwrite(out.data(), 8, n, stdout);
  CASES
}
