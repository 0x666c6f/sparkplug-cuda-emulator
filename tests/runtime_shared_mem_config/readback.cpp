// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

template <typename Config>
static bool read_config(cudaError_t (CUDARTAPI* query)(Config*), Config initial) {
  constexpr std::uint32_t before = 0x02c4a6e8;
  constexpr std::uint32_t after = 0xf1d3b597;
  struct GuardedConfig {
    std::uint32_t before;
    Config value;
    std::uint32_t after;
  } output{before, initial, after};

  const auto status = query(&output.value);
  if (output.before != before || output.after != after) {
    std::fputs("configuration query changed an adjacent guard\n", stderr);
    return false;
  }
  std::printf("%d\t%d\t%d\n", static_cast<int>(initial),
              static_cast<int>(status), static_cast<int>(output.value));
  return true;
}

int main(int argc, char** argv) {
  const bool wrong_selector = argc == 2 && std::strcmp(argv[1], "--cache") == 0;
  if (argc != 1 && !wrong_selector) return 2;
  if (cudaSetDevice(0) != cudaSuccess) {
    std::fputs("cudaSetDevice(0) failed\n", stderr);
    return 1;
  }
  std::puts("initial\tstatus\tvalue");
  const bool ok = wrong_selector
      ? read_config(cudaDeviceGetCacheConfig, cudaFuncCachePreferShared) &&
            read_config(cudaDeviceGetCacheConfig, cudaFuncCachePreferL1)
      : read_config(cudaDeviceGetSharedMemConfig, cudaSharedMemBankSizeFourByte) &&
            read_config(cudaDeviceGetSharedMemConfig, cudaSharedMemBankSizeEightByte);
  return ok ? 0 : 1;
}
