// SPDX-License-Identifier: Apache-2.0
// Scalar vshl and vshr with a secondary operation (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py
// (outside API 1), as a GB10 gives them (tests/ptx_video_scalar_shift_secondary).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SHIFT_SECONDARY_H
#define CUDA_EMULATOR_PTX_VIDEO_SHIFT_SECONDARY_H

#include "cuda_emu.h"

namespace emu::ptx::video_shift_secondary {

enum Op2 { plus, lower, upper };

// vshl and vshr d, a, b, c with .add, .min or .max: a is read by its type; the u32 count is clamped to 32 (.clamp) or
// taken modulo 32 (.wrap); the shift is exact (vshr of a signed a is arithmetic); .sat clamps the shifted value to the
// destination type; c is read by the destination type; the secondary operation adds c or takes the smaller or the
// larger exactly; the low 32 bits are kept.
template <bool DSigned, bool ASigned, bool Left, bool Clamp, bool Sat, Op2 O2>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a);
  const unsigned n = Clamp ? (b > 32u ? 32u : unsigned(b)) : unsigned(b & 31u);
  // a shifted left by at most 32 fits in 65 bits: keep it exact in a 128-bit integer.
  __int128 t = Left ? __int128(x) * (__int128(1) << n) : __int128(x >> n);
  if (Sat) {
    const __int128 lo = DSigned ? -(__int128(1) << 31) : 0, hi = DSigned ? (__int128(1) << 31) - 1 : (__int128(1) << 32) - 1;
    t = t < lo ? lo : t > hi ? hi : t;
  }
  const __int128 z = DSigned ? __int128(int32_t(c)) : __int128(c);
  const __int128 r = O2 == plus ? t + z : O2 == lower ? (t < z ? t : z) : (t < z ? z : t);
  return uint32_t(r);
}

}  // namespace emu::ptx::video_shift_secondary

#endif
