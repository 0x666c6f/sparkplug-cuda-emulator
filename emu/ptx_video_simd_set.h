// SPDX-License-Identifier: Apache-2.0
// SIMD vset2 and vset4 (PTX ISA 9.5 Section 9.7.17.7) for tools/inline_ptx.py (outside API 1), as a GB10 gives them
// (tests/ptx_video_simd_set).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SIMD_SET_H
#define CUDA_EMULATOR_PTX_VIDEO_SIMD_SET_H

#include "cuda_emu.h"

namespace emu::ptx::video_simd_set {

enum Cmp { eq, ne, lt, le, gt, ge };

// vset2 (Width 16) and vset4 (Width 8) d, a, b, c with the default lane selectors and mask: each lane of a and b is
// read by the type of its operand and compared exactly, giving 1 or 0. Without .add each result goes into its lane of
// d; with .add, d is c plus the sum of the lane results, in 32 bits.
template <unsigned Width, bool ASigned, bool BSigned, Cmp C, bool Add>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const uint32_t mask = (1u << Width) - 1u, sign = 1u << (Width - 1u);
  uint32_t d = 0, sum = 0;
  for (unsigned i = 0; i < 32u; i += Width) {
    const uint32_t ua = (a >> i) & mask, ub = (b >> i) & mask;
    const int32_t x = ASigned && (ua & sign) ? int32_t(ua) - int32_t(mask) - 1 : int32_t(ua);
    const int32_t y = BSigned && (ub & sign) ? int32_t(ub) - int32_t(mask) - 1 : int32_t(ub);
    const bool p = C == eq ? x == y : C == ne ? x != y : C == lt ? x < y : C == le ? x <= y : C == gt ? x > y : x >= y;
    d |= uint32_t(p) << i;
    sum += uint32_t(p);
  }
  return Add ? c + sum : d;
}

}  // namespace emu::ptx::video_simd_set

#endif
