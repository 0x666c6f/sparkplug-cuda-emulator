// SPDX-License-Identifier: Apache-2.0
// nan_tags TAGS [wrong]    nan and std::nan of each tag against a GB10's word: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all. A tag is read at run time, so no compiler folds it.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include "device_math.h"

static unsigned long long code(double v) { unsigned long long w; std::memcpy(&w, &v, 8); return w; }

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "nan_tags TAGS [wrong]\n"), 2;
  int read, answers = 0, refused = 0;
  char hex[512];
  unsigned long long want;
  while ((read = std::fscanf(f, "%511s %llx", hex, &want)) == 2) {
    std::string tag;  // the tag, from its bytes in hexadecimal; - is the empty one
    for (const char* c = hex; *hex != '-' && c[0] && c[1]; c += 2) tag += char(std::stoi(std::string(c, 2), nullptr, 16));
    want ^= (unsigned long long)(argc == 3);
    for (const double r : {nan(tag.c_str()), std::nan(tag.c_str())}) {
      ++answers;
      if (code(r) == want) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "nan(\"%s\") is %016llX, not %016llX\n", tag.c_str(), code(r), want);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
