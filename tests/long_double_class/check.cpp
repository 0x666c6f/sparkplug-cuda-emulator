// SPDX-License-Identifier: Apache-2.0
// long_double_class WORDS [wrong]    __signbitl, __finitel, __isinfl and __isnanl of each word as CUDA 13.0 and 13.5 against a GB10, by name and by template: see README.md
// wrong: each expected answer turned. It prints the number of answers that are not the expected ones, of all. A word is read at run time, so no compiler folds it.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "device_math.h"
// The names are the functions of CUDA_EMU_MATH_TOOLKIT, 13.5 by default; cuda_emu_class_signbitl<OTHER> and the other three are those of the other toolkit.
#if CUDA_EMU_MATH_TOOLKIT == 13000
#define OTHER 13050
#else
#define OTHER 13000
#endif

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "long_double_class WORDS [wrong]\n"), 2;
  int read, answers = 0, refused = 0, want[8];
  unsigned long long w;
  char line[256];
  while (std::fgets(line, sizeof line, f)) {
    if (*line == '#') continue;
    read = std::sscanf(line, "%llx %d %d %d %d %d %d %d %d", &w, want, want + 1, want + 2, want + 3, want + 4, want + 5, want + 6, want + 7);
    if (read != 9) return std::fprintf(stderr, "a line ends early: %s", line), 2;
    double d;
    std::memcpy(&d, &w, 8);
    const long double x = d;
    const int names_at = CUDA_EMU_MATH_TOOLKIT == 13000 ? 0 : 4, other_at = 4 - names_at;  // want: 13.0's four, then 13.5's
    int got[8];
    got[names_at] = __signbitl(x), got[names_at + 1] = __finitel(x), got[names_at + 2] = __isinfl(x), got[names_at + 3] = __isnanl(x);
    got[other_at] = cuda_emu_class_signbitl<OTHER>(x), got[other_at + 1] = cuda_emu_class_finitel<OTHER>(x);
    got[other_at + 2] = cuda_emu_class_isinfl<OTHER>(x), got[other_at + 3] = cuda_emu_class_isnanl<OTHER>(x);
    static const char* const names[4] = {"__signbitl", "__finitel", "__isinfl", "__isnanl"};
    for (int i = 0; i < 8; ++i) {
      ++answers;
      if (got[i] == (argc == 3 ? 1 - want[i] : want[i])) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s of %016llX is %d as CUDA %s, not %d\n", names[i % 4], w, got[i], i < 4 ? "13.0" : "13.5", want[i]);
    }
  }
  std::fclose(f);
  std::printf("%d of %d refused\n", refused, answers);
}
