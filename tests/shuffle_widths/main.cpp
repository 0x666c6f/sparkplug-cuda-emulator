// SPDX-License-Identifier: Apache-2.0
#include KERNEL  // index.cu or partner.cu
#include <stdio.h>
#include <vector>
int main() {
  std::vector<uint8_t> host(kFrom + kOut, 0xA5);
  fill(host.data());
#ifdef CUDA_EMU_NVCC
  alignas(128) static uint8_t region[8192], memory[kFrom + kOut];
  memcpy(memory, host.data(), host.size());
  emu::shared_region(region, sizeof region);
  emu::run_grid(kBlocks, kLanes, 0, [&] { shuffles(memory, memory + kFrom); });
  memcpy(host.data(), memory, host.size());
#else
  uint8_t* device;
  if (cudaMalloc(&device, host.size()) != cudaSuccess || cudaMemcpy(device, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  shuffles<<<kBlocks, kLanes>>>(device, device + kFrom);
  if (cudaGetLastError() != cudaSuccess || cudaMemcpy(host.data(), device, host.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  return fwrite(host.data(), 1, host.size(), stdout) != host.size();
}
