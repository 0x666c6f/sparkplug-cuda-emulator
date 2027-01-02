// SPDX-License-Identifier: Apache-2.0
#include "nvcc.h"

#include <array>
#include <cstdio>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view mode = argv[1];
  if (mode != "live" && mode != "absent") return 2;

  constexpr unsigned mask = 0x0000ffff;
  constexpr int width = 32;
  constexpr unsigned sentinel = 0xdeadbeef;
  const int source = mode == "live" ? 3 : 20;
  std::array<unsigned, 32> result{};
  result.fill(sentinel);

  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, 32, 0, [&] {
    const unsigned lane = threadIdx.x;
    if ((mask >> lane) & 1u)
      result[lane] = __shfl_sync(mask, lane, source, width);
  });

  if (mode == "absent") {
    std::fputs("absent-source call returned\n", stderr);
    return 3;
  }
  for (unsigned lane = 0; lane < result.size(); ++lane) {
    const unsigned expected = ((mask >> lane) & 1u) ? 3u : sentinel;
    if (result[lane] != expected) {
      std::fprintf(stderr, "lane %u returned 0x%08x, expected 0x%08x\n", lane, result[lane], expected);
      return 1;
    }
  }
  std::puts("16 callers returned 0x00000003, 16 inactive words remained 0xdeadbeef");
}
