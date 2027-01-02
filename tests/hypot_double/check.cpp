// SPDX-License-Identifier: Apache-2.0
// hypot_double PAIRS [wrong|naive]    hypot of doubles against a GB10's answers near overflow and underflow, for close and far operands, infinities and NaNs: see README.md. wrong: each expected word with its last bit
// turned. naive: the root of the plain sum of the squares in the place of hypot
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#include "device_math.h"

typedef unsigned long long U;
static_assert(std::is_same<decltype(hypot(1.0, 1.0f)), double>::value && std::is_same<decltype(std::hypot(1, 1)), double>::value && std::is_same<decltype(hypot(1.0f, 1.0f)), float>::value, "the overloads");
static double number(U w) { double v; std::memcpy(&v, &w, 8); return v; }
static U code(double v) { U w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  const bool wrong = argc == 3 && !std::strcmp(argv[2], "wrong"), naive = argc == 3 && !std::strcmp(argv[2], "naive");
  std::FILE* const f = argc == 2 || wrong || naive ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "hypot_double PAIRS [wrong|naive]\n"), 2;
  int read, answers = 0, refused = 0;
  U v, w, want;
  char mark[8];
  while ((read = std::fscanf(f, "%llx %llx %llx %7s", &v, &w, &want, mark)) == 4) {
    const double x = number(v), y = number(w), plain = std::sqrt(x * x + y * y);
    for (const U r : {code(naive ? plain : hypot(x, y)), code(naive ? plain : std::hypot(x, y))}) {
      ++answers;
      if (r == (want ^ U(wrong))) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "hypot(%016llX, %016llX) is %016llX, not %016llX (%s)\n", v, w, r, want, mark);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
