// SPDX-License-Identifier: Apache-2.0
// hypot_double_scale PAIRS [wrong]    hypot of doubles against a GB10's answers where a plain square overflows or gets subnormal and the length does not: see README.md. wrong: each expected word with its last bit
// turned
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include "device_math.h"

typedef unsigned long long U;
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "hypot_double_scale PAIRS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  U x, y, want;
  char kind[24];
  while ((read = std::fscanf(f, "%llx %llx %llx %23s", &x, &y, &want, kind)) == 4) {
    want ^= U(argc == 3);
    for (const double r : {hypot(number(x), number(y)), std::hypot(number(x), number(y))}) {
      ++answers;
      if (code(r) == want) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "hypot(%016llX, %016llX) is %016llX, not %016llX (%s)\n", x, y, code(r), want, kind);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
