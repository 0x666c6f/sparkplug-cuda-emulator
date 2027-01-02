// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_NAMED_BARRIERS
#include "cuda_builtins.h"
#include <cstdint>
#include <cstdio>

alignas(16) thread_local uint32_t smem[2048];
#include "golden.h"
#include "kernels.h"

int main(int argc, char**) {
  uint32_t out[kBlocks * kThreads]{};
  emu::shared_region(smem, sizeof smem);
  if (argc > 1) {
    emu::run_grid(1, kThreads, kShared, [&] { count_and_none(out); });
    return 0;
  }
  emu::run_grid(kBlocks, kThreads, kShared, [&] { three_and_one(out); });
  for (uint32_t lane = 0; lane < kBlocks * kThreads; ++lane) {
    if (out[lane] != golden::three_and_one[lane]) {
      std::fprintf(stderr, "lane %u: expected %08x, got %08x\n", lane, golden::three_and_one[lane], out[lane]);
      return 1;
    }
  }
  return 0;
}
