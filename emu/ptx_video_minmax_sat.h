// SPDX-License-Identifier: Apache-2.0
// SIMD video minimum, maximum and average with .sat (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py (outside API 1),
// as a GB10 gives them (tests/ptx_video_simd_minmax_sat). .sat changes nothing: every result already fits the lane.
#ifndef CUDA_EMULATOR_PTX_VIDEO_MINMAX_SAT_H
#define CUDA_EMULATOR_PTX_VIDEO_MINMAX_SAT_H

#include "cuda_emu.h"

namespace emu::ptx::video_minmax_sat {

enum Op { min, max, average };

// vmin2, vmax2, vavrg2, vmin4, vmax4 and vavrg4 with all lanes of d written: each Bits-bit lane of a and b read by
// its type; the smaller, the larger, or half the exact sum with a tie rounded away from zero; cut to the lane.
// c does not change d.
template <unsigned Bits, bool Signed, Op O>
inline uint32_t simd(uint32_t a, uint32_t b, uint32_t) {
  constexpr uint32_t mask = (1u << Bits) - 1u;
  uint32_t d = 0;
  for (unsigned i = 0; i < 32u / Bits; ++i) {
    int32_t x = int32_t(a >> (i * Bits) & mask), y = int32_t(b >> (i * Bits) & mask);
    if (Signed) {
      x -= x >> (Bits - 1) ? int32_t(1u << Bits) : 0;
      y -= y >> (Bits - 1) ? int32_t(1u << Bits) : 0;
    }
    int32_t r;
    if (O == min) {
      r = x < y ? x : y;
    } else if (O == max) {
      r = x > y ? x : y;
    } else {
      const int32_t s = x + y, h = ((s < 0 ? -s : s) + 1) >> 1;
      r = s < 0 ? -h : h;
    }
    d |= (uint32_t(r) & mask) << (i * Bits);
  }
  return d;
}

}  // namespace emu::ptx::video_minmax_sat

#endif
