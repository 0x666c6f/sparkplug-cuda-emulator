// SPDX-License-Identifier: Apache-2.0
// SIMD video instructions with .add (PTX ISA 9.5 Section 9.7.17.7) for tools/inline_ptx.py (outside API 1), as a GB10
// gives them (tests/ptx_video_simd_accumulate).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SIMD_ACCUMULATE_H
#define CUDA_EMULATOR_PTX_VIDEO_SIMD_ACCUMULATE_H

#include "cuda_emu.h"

namespace emu::ptx::video_simd_accumulate {

enum Op { add, sub, average, absdiff, min, max };

// vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2 (Width 16) and their four-lane forms (Width 8) with .add and the default
// lane selectors and mask: each lane of a and b is read by the type of its operand; the lane results are exact (vavrg
// halves the exact sum with a tie rounded away from zero); d is c plus the sum of the lane results, in 32 bits.
template <unsigned Width, bool ASigned, bool BSigned, Op O>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const uint32_t mask = (1u << Width) - 1u, sign = 1u << (Width - 1u);
  uint32_t sum = c;
  for (unsigned i = 0; i < 32u; i += Width) {
    const uint32_t ua = (a >> i) & mask, ub = (b >> i) & mask;
    const int32_t x = ASigned && (ua & sign) ? int32_t(ua) - int32_t(mask) - 1 : int32_t(ua);
    const int32_t y = BSigned && (ub & sign) ? int32_t(ub) - int32_t(mask) - 1 : int32_t(ub);
    const int32_t s = x + y;
    const int32_t t = O == add ? s : O == sub ? x - y : O == average ? (s >= 0 ? (s + 1) >> 1 : -((1 - s) >> 1))
                    : O == absdiff ? (x < y ? y - x : x - y) : O == min ? (x < y ? x : y) : (x < y ? y : x);
    sum += uint32_t(t);
  }
  return sum;
}

}  // namespace emu::ptx::video_simd_accumulate

#endif
