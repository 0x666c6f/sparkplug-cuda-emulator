// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "calls.h"
#include "device_math.h"

int main(int argc, char** argv) {
  if (argc != 2 || !argv[1][0]) return 2;
  const bool sampled = std::strcmp(argv[1], "sample") == 0;
  char* end = nullptr;
  const unsigned long chunk = sampled ? 0 : std::strtoul(argv[1], &end, 10);
  if (!sampled && (*end || chunk >= 256)) return 2;

  const uint32_t first = uint32_t(chunk) << 24;
  std::vector<uint32_t> out(sampled ? kSample : 1u << 24);
  for (uint32_t i = 0; i < out.size(); ++i) {
    const uint32_t input = sampled ? sample(i, 2).x : first + i;
    out[i] = emu::bits<uint32_t>(tanf(emu::bits<float>(input)));
  }
  return std::fwrite(out.data(), sizeof(uint32_t), out.size(), stdout) == out.size() ? 0 : 1;
}
