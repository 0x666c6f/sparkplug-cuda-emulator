// SPDX-License-Identifier: Apache-2.0
// Scalar video instructions with mixed operand types (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py (outside
// API 1), as a GB10 gives them (tests/ptx_video_scalar_mixed).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_MIXED_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_MIXED_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar_mixed {

enum Op { add, sub, absdiff, min, max };

// vadd, vsub, vabsdiff, vmin and vmax d, a, b: a and b read as 32-bit words by their types and combined exactly; .sat
// clamps the result to the destination type; otherwise the low 32 bits are kept.
template <bool DSigned, bool ASigned, bool BSigned, Op O, bool Sat>
inline uint32_t word(uint32_t a, uint32_t b) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a), y = BSigned ? int64_t(int32_t(b)) : int64_t(b);
  int64_t t = O == add ? x + y : O == sub ? x - y : O == absdiff ? (x < y ? y - x : x - y) : O == min ? (x < y ? x : y) : (x < y ? y : x);
  if (Sat) {
    const int64_t lo = DSigned ? -(int64_t(1) << 31) : 0, hi = DSigned ? (int64_t(1) << 31) - 1 : (int64_t(1) << 32) - 1;
    t = t < lo ? lo : t > hi ? hi : t;
  }
  return uint32_t(t);
}

}  // namespace emu::ptx::video_scalar_mixed

#endif
