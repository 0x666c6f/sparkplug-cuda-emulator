// SPDX-License-Identifier: Apache-2.0
// The 65 cases of cases.h in a kernel, from the same source for nvcc and for the emulator (device.cu is the first program of the GB10).
// cases IN OUT: IN is not read; OUT gets, for each case, its name, a newline and its answers for 65,536 inputs, as device.cu prints them.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "cases.h"

template <class Case> struct Kernel { __device__ void operator()(const Input* in, u64* out, u32 n) const {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef FAULT_NEXT  // the answer of the next input
  if (i < n) out[i] = Case::answer(in[(i + 1) % n]);
#else
  if (i < n) out[i] = Case::answer(in[i]);
#endif
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  constexpr u32 n = 65536;
  std::vector<Input> in(n); std::vector<u64> out(n); FILE* to = std::fopen(argv[2], "wb");
  for (u32 i = 0; i < n; ++i) in[i] = input(i);
  cuda::stream stream{cuda::devices[0]}; Input* din; u64* dout;
  if (!to || cudaMalloc(&din, n * sizeof *din) || cudaMalloc(&dout, n * sizeof *dout) || cudaMemcpy(din, in.data(), n * sizeof *din, cudaMemcpyHostToDevice)) return 1;
  const auto config = cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(n / 256));
#define X(name)                                                                                            \
  cuda::launch(stream, config, Kernel<Case_##name>{}, (const Input*)din, dout, n); stream.sync();           \
  if (cudaMemcpy(out.data(), dout, n * sizeof *dout, cudaMemcpyDeviceToHost)) return 1;                    \
  std::fputs(#name "\n", to), std::fwrite(out.data(), 8, n, to);
  CASES
  return std::fclose(to);
}
