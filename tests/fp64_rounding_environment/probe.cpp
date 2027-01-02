// SPDX-License-Identifier: Apache-2.0
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using DoubleFunction = double (*)(double);
static DoubleFunction volatile host_rint = static_cast<DoubleFunction>(&::rint);
static DoubleFunction volatile host_nearbyint = static_cast<DoubleFunction>(&::nearbyint);

#include "device_math.h"

#ifdef WRONG_SIGNATURE
using RequiredFunction = float (*)(double);
#else
using RequiredFunction = DoubleFunction;
#endif

static auto device_rint = static_cast<RequiredFunction>(&::rint);
static auto device_nearbyint = static_cast<RequiredFunction>(&::nearbyint);

static unsigned long long word(double x) {
  unsigned long long bits;
  static_assert(sizeof bits == sizeof x);
  std::memcpy(&bits, &x, sizeof x);
  return bits;
}

int main() {
  std::vector<unsigned long long> inputs;
  unsigned long long bits;
  while (std::scanf("%llx", &bits) == 1) inputs.push_back(bits);
  if (!std::feof(stdin) || inputs.empty()) return 2;

  const int modes[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const int original = std::fegetround();
  for (unsigned mode = 0; mode < sizeof modes / sizeof *modes; ++mode) {
    if (std::fesetround(modes[mode]) || std::fegetround() != modes[mode]) return 3;
    for (auto input : inputs) {
      double value;
      std::memcpy(&value, &input, sizeof value);
      std::printf("%u %016llx %016llx %016llx %016llx %016llx\n", mode, input, word(device_rint(value)),
                  word(device_nearbyint(value)), word(host_rint(value)), word(host_nearbyint(value)));
      if (std::fegetround() != modes[mode]) return 4;
    }
  }
  return std::fesetround(original) ? 5 : 0;
}
