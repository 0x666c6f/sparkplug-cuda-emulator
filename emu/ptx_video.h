// SPDX-License-Identifier: Apache-2.0
// SIMD video instructions (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py (outside API 1), as a GB10 gives them
// (tests/ptx_video_simd_add).
#ifndef CUDA_EMULATOR_PTX_VIDEO_H
#define CUDA_EMULATOR_PTX_VIDEO_H

#include "cuda_emu.h"

namespace emu::ptx::video {

// vadd2, vsub2, vadd4 and vsub4 with all lanes of d written: each Bits-bit lane of a and b read by its type,
// added or subtracted exactly, clamped to the lane with .sat and cut to it without. c does not change d.
template <unsigned Bits, bool Signed, bool Sub, bool Sat>
inline uint32_t simd_add(uint32_t a, uint32_t b, uint32_t) {
  constexpr uint32_t mask = (1u << Bits) - 1u;
  constexpr int32_t lo = Signed ? -(1 << (Bits - 1)) : 0;
  constexpr int32_t hi = Signed ? (1 << (Bits - 1)) - 1 : int32_t(mask);
  uint32_t d = 0;
  for (unsigned i = 0; i < 32u / Bits; ++i) {
    int32_t x = int32_t(a >> (i * Bits) & mask), y = int32_t(b >> (i * Bits) & mask);
    if (Signed) {
      x -= x >> (Bits - 1) ? int32_t(1u << Bits) : 0;
      y -= y >> (Bits - 1) ? int32_t(1u << Bits) : 0;
    }
    int32_t r = Sub ? x - y : x + y;
    if (Sat) r = r < lo ? lo : r > hi ? hi : r;
    d |= (uint32_t(r) & mask) << (i * Bits);
  }
  return d;
}

}  // namespace emu::ptx::video

#endif
