// SPDX-License-Identifier: Apache-2.0
// Scalar vset with a secondary operation (PTX ISA 9.5 Section 9.7.17.6) for tools/inline_ptx.py (outside API 1), as a
// GB10 gives it (tests/ptx_video_scalar_set_secondary).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SET_SECONDARY_H
#define CUDA_EMULATOR_PTX_VIDEO_SET_SECONDARY_H

#include "cuda_emu.h"

namespace emu::ptx::video_set_secondary {

enum Cmp { eq, ne, lt, le, gt, ge };
enum Op2 { plus, lower, upper };

// vset d, a, b, c with a comparison and .add, .min or .max: a and b are read by their types and compared exactly; the
// result is 1 or 0; c is read by the type of a (the signedness the PTX ISA leaves open, as a GB10 gives it); the
// secondary operation adds c or takes the smaller or the larger exactly; the low 32 bits are kept.
template <bool ASigned, bool BSigned, Cmp C, Op2 O2>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a), y = BSigned ? int64_t(int32_t(b)) : int64_t(b);
  const bool p = C == eq ? x == y : C == ne ? x != y : C == lt ? x < y : C == le ? x <= y : C == gt ? x > y : x >= y;
  const int64_t t = p ? 1 : 0, z = ASigned ? int64_t(int32_t(c)) : int64_t(c);
  const int64_t r = O2 == plus ? t + z : O2 == lower ? (t < z ? t : z) : (t < z ? z : t);
  return uint32_t(r);
}

}  // namespace emu::ptx::video_set_secondary

#endif
