// SPDX-License-Identifier: Apache-2.0
#include "cases.h"

#include "api.h"
#include "cuda_builtins.h"

#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <out.bin>\n", argv[0]);
    return 2;
  }

  alignas(128) static uint8_t shared_mem[4096];
  std::vector<uint64_t> out(32, 0);
  uint64_t* dst = out.data();
  emu::shared_region(shared_mem, sizeof shared_mem);
  emu::run_grid(1, 32, 0, [dst]() {
    const int tid = static_cast<int>(threadIdx.x);
    dst[tid] = optional_swap_empty_checks::eval_case(tid);
  });

  FILE* f = std::fopen(argv[1], "wb");
  if (!f) {
    std::perror("fopen");
    return 1;
  }
  if (std::fwrite(out.data(), sizeof(uint64_t), out.size(), f) != out.size()) {
    std::fclose(f);
    return 1;
  }
  std::fclose(f);
  return 0;
}
