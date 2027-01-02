// SPDX-License-Identifier: Apache-2.0
#include "cuda_builtins.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include "ptx_traps.h"

int main() {
  constexpr uint16_t sentinel = 0xdead;
  alignas(128) static uint16_t shared[4096];
  std::array<uint16_t, 34> out{};
  out.fill(sentinel);
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, 32, 32 * sizeof(uint16_t), [&] {
    const unsigned lane = threadIdx.x;
    shared[lane] = uint16_t(0x9000 + lane * 19);
#ifdef GENERIC_V8_B8
    const uint64_t address = reinterpret_cast<uintptr_t>(shared + (lane & ~3u));
    uint16_t words[8] = {};
    asm volatile("ld.acquire.cta.v8.b8 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=h"(words[0]), "=h"(words[1]), "=h"(words[2]), "=h"(words[3]),
                   "=h"(words[4]), "=h"(words[5]), "=h"(words[6]), "=h"(words[7])
                 : "l"(address) : "memory");
    out[lane + 1] = words[0];
#else
    const uint32_t address = uint32_t(__cvta_generic_to_shared(shared + lane));
    uint16_t word = 0;
    asm volatile("ld.acquire.cta.shared.b16 %0, [%1];"
                 : "=h"(word) : "r"(address) : "memory");
    out[lane + 1] = word;
#endif
  });
  if (out.front() != sentinel || out.back() != sentinel) return 1;
  for (unsigned lane = 0; lane < 32; ++lane)
    if (out[lane + 1] != uint16_t(0x9000 + lane * 19)) return 2;
  std::puts("32 exact shared.b16 words, both 0xdead guards intact");
}
