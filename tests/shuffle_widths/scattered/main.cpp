// SPDX-License-Identifier: Apache-2.0
#include "kernel.cu"
#include <stdio.h>
#include <vector>
int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Case> cases;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  const uint32_t n = uint32_t(cases.size());
  std::vector<uint8_t> out(size_t(n) * kTypes * kLanes * 8, 0xA5);
#ifdef CUDA_EMU_NVCC
  alignas(128) static uint8_t region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(n * kTypes, kLanes, 0, [&] { shuffles(cases.data(), out.data(), n); });
#else
  Case* a;
  uint8_t* b;
  if (cudaMalloc(&a, n * sizeof(Case)) || cudaMalloc(&b, out.size()) || cudaMemcpy(a, cases.data(), n * sizeof(Case), cudaMemcpyHostToDevice) || cudaMemcpy(b, out.data(), out.size(), cudaMemcpyHostToDevice)) return 3;
  shuffles<<<n * kTypes, kLanes>>>(a, b, n);
  if (cudaGetLastError() || cudaMemcpy(out.data(), b, out.size(), cudaMemcpyDeviceToHost)) return 4;
#endif
  return fwrite(out.data(), 1, out.size(), stdout) != out.size();
}
