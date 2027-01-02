// SPDX-License-Identifier: Apache-2.0
#include "cuda_builtins.h"
#include <cstdint>
#include <cstdio>
#include "ptx_traps.h"

int main() {
  constexpr unsigned lanes = 32;
  constexpr unsigned words_per_lane = 8;
  constexpr uint16_t sentinel = 0xdead;
  alignas(128) static uint16_t shared[4096];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, lanes, (lanes * words_per_lane + 2) * sizeof(uint16_t), [&] {
    const unsigned lane = threadIdx.x;
    uint16_t* const target = shared + lane * words_per_lane;
    for (unsigned word = 0; word < words_per_lane; ++word) target[word] = sentinel;
    if (lane == 0) {
      shared[lanes * words_per_lane] = sentinel;
      shared[lanes * words_per_lane + 1] = sentinel;
    }
    const uint16_t value = uint16_t(0x9000 + lane * 19);
#ifdef GENERIC_V8_B16_STORE
    const uint64_t address = reinterpret_cast<uintptr_t>(target);
    asm volatile("st.release.cta.v8.b16 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(address), "h"(value), "h"(uint16_t(value + 1)), "h"(uint16_t(value + 2)),
                    "h"(uint16_t(value + 3)), "h"(uint16_t(value + 4)), "h"(uint16_t(value + 5)),
                    "h"(uint16_t(value + 6)), "h"(uint16_t(value + 7)) : "memory");
#else
    const uint32_t address = uint32_t(__cvta_generic_to_shared(target));
    asm volatile("st.release.cta.shared.b16 [%0], %1;" :: "r"(address), "h"(value) : "memory");
#endif
  });
  for (unsigned lane = 0; lane < lanes; ++lane) {
    const uint16_t* const target = shared + lane * words_per_lane;
    if (target[0] != uint16_t(0x9000 + lane * 19)) return 1;
    for (unsigned word = 1; word < words_per_lane; ++word)
      if (target[word] != sentinel) return 2;
  }
  if (shared[lanes * words_per_lane] != sentinel || shared[lanes * words_per_lane + 1] != sentinel)
    return 3;
  std::puts("32 exact shared.b16 stores, 224 neighboring words and two 0xdead guards intact");
}
