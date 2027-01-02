// SPDX-License-Identifier: Apache-2.0
// Replay the captured words of cyl_bessel_i0 and cyl_bessel_i1. With "wrong",
// flip the last bit of every expected word as the one-ulp fault control.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include "device_math.h"

static double number(uint64_t w) {
  double x;
  std::memcpy(&x, &w, sizeof x);
  return x;
}

static uint64_t word(double x) {
  uint64_t w;
  std::memcpy(&w, &x, sizeof w);
  return w;
}

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "wrong"))) {
    std::fprintf(stderr, "usage: check CAPTURE [wrong]\n");
    return 2;
  }
  const bool wrong = argc == 3;
  std::FILE* const file = std::fopen(argv[1], "r");
  if (!file) return 2;
  char line[256];
  int rows = 0, bad0 = 0, bad1 = 0;
  while (std::fgets(line, sizeof line, file)) {
    if (*line == '#' || *line == '\n') continue;
    unsigned long long x, want0, want1;
    if (std::sscanf(line, "%llx %llx %llx", &x, &want0, &want1) != 3) {
      std::fclose(file);
      return 2;
    }
    const double input = number(uint64_t(x));
    uint64_t got0 = word(cyl_bessel_i0(input)), got1 = word(cyl_bessel_i1(input));
    if (wrong) want0 ^= 1, want1 ^= 1;
    bad0 += uint64_t(want0) != got0;
    bad1 += uint64_t(want1) != got1;
    ++rows;
  }
  std::fclose(file);
  std::printf("rows=%d i0_differences=%d i1_differences=%d\n", rows, bad0, bad1);
  return rows ? 0 : 2;
}
