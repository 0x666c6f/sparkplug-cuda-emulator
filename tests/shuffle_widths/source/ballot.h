// SPDX-License-Identifier: Apache-2.0
// Job 878, partition 5 and predicate witnesses 11, 15 and 16.
#pragma once
#include "cuda_builtins.h"

namespace {
void sparse_ballot(uint32_t* out) {
  constexpr uint32_t yes_masks[] = {
    0, 0xffffffffu, 1, 0x80000000u, 0xfffffffeu, 0x7fffffffu,
    0xaaaaaaaau, 0x2000, 0x0f0f3c5a, 0xc0000021u
  };
  constexpr float predicates[] = {-1.5f, 0.5f, -0.75f};
  const unsigned thread = threadIdx.x;
  const unsigned lane = thread % 32;
  uint32_t mask = 0;
  for (unsigned peer = lane % 5; peer < 32; peer += 5)
    mask |= 1u << peer;

  for (unsigned witness = 0; witness < 3; ++witness) {
    for (unsigned set = 0; set < 10; ++set) {
      const bool vote = (yes_masks[(set + 3 * (thread / 32) + blockIdx.x) % 10] >> lane) & 1u;
      volatile float predicate = vote ? predicates[witness] : 0.0f;
      const unsigned index = (witness * 10 + set) * 128 + blockIdx.x * 64 + thread;
      out[index] = __ballot_sync(mask, float(predicate));
    }
  }
}
}
