// SPDX-License-Identifier: Apache-2.0
// min_max_mixed > answers.bin    the words of mixed.h, form after form, as capture.cu writes them. ORDER: 0 cuda_emu.h alone, which has only min for two types, 1 and 2 with device_math.h behind it and before it
#if ORDER == 2
#include "device_math.h"
#endif
#include "cuda_emu.h"
#if ORDER == 1
#include "device_math.h"
#endif
#include <cstdio>
#include "mixed.h"

int main() {
  static Words r[kPairs];
#define WORDS(f, A, B)                                                                                     \
  for (uint32_t i = 0; i < kPairs; ++i) r[i] = words(f(number<A>(i / kNumbers), number<B>(i % kNumbers))); \
  if (std::fwrite(r, sizeof r, 1, stdout) != 1) return 1;
#define DO_min(A, B) WORDS(min, A, B)
#if ORDER == 0
#define DO_max(A, B)
#else
#define DO_max(A, B) WORDS(max, A, B)
#endif
#define X(k, f, A, B) DO_##f(A, B)
  FORMS(X)
}
