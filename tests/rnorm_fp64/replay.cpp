// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "device_math.h"
#include "words.h"

static bool emit(int dim, const uint64_t (&words)[40]) {
  double values[40];
  std::memcpy(values, words, sizeof values);
  const double result = rnorm(dim, values);
  uint64_t bits;
  std::memcpy(&bits, &result, sizeof bits);
  std::array<unsigned char, 8> bytes;
  for (size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<unsigned char>(bits >> (8 * i));
  return std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size();
}

int main(int argc, char** argv) {
  if (argc == 1) {
    int dim;
    while (std::fread(&dim, sizeof dim, 1, stdin) == 1) {
      uint64_t words[40];
      if (std::fread(words, sizeof words[0], 40, stdin) != 40 || !emit(dim, words))
        return 2;
    }
    return std::feof(stdin) && !std::ferror(stdin) ? 0 : 2;
  }
  if (argc != 3)
    return 2;

  const int family = std::atoi(argv[1]);
  const int chunk = std::atoi(argv[2]);
  uint64_t seed = family_seed(family, chunk);
  for (unsigned i = 0; i < (1u << 18); ++i) {
    uint64_t words[40];
    const int dim = family_vector(family, seed, words);
    if (!emit(dim, words))
      return 2;
  }
  return std::fflush(stdout) == 0 ? 0 : 2;
}
