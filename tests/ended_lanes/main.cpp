// SPDX-License-Identifier: Apache-2.0
// program CASES FIRST LAST > words      the kernels that nvcc took for the GB10, unchanged. Every operation from FIRST to LAST, each with guard words on both sides
#include KERNEL
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#ifdef SET_reductions
constexpr uint32_t kWords = 32;
#define KERNEL_OF reduce
#else
constexpr uint32_t kWords = 64;
#define KERNEL_OF partial
#endif
constexpr uint32_t kGuard = 256;
int main(int argc, char** argv) {
  FILE* const f = argc == 4 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Case> cases;
  for (Case c; fread(&c, sizeof c, 1, f) == 1;) cases.push_back(c);
  alignas(128) static uint8_t region[8192];
  for (uint32_t op = uint32_t(atoi(argv[2])); op <= uint32_t(atoi(argv[3])); ++op) {
    std::vector<uint32_t> out(kWords * cases.size() + 2 * kGuard, kUnset);
    for (uint32_t i = 0; i < kGuard; ++i) out[i] = out[out.size() - 1 - i] = 0x600DCAFEu + i;
    emu::shared_region(region, sizeof region);
    emu::run_grid(uint32_t(cases.size() / kRounds), 32, 0, [&] { KERNEL_OF(cases.data(), out.data() + kGuard, op); });
    for (uint32_t i = 0; i < kGuard; ++i)
      if (out[i] != 0x600DCAFEu + i || out[out.size() - 1 - i] != 0x600DCAFEu + i) return fprintf(stderr, "a guard word has changed\n"), 5;
    if (fwrite(out.data() + kGuard, 4, out.size() - 2 * kGuard, stdout) != out.size() - 2 * kGuard) return 6;
  }
}
