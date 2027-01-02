// SPDX-License-Identifier: Apache-2.0
// Scalar vshl and vshr without a secondary operation (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py (outside
// API 1), as a GB10 gives them (tests/ptx_video_scalar_shift).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_SHIFT_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_SHIFT_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar_shift {

// vshl and vshr d, a, b: a is read by its type; the u32 count is clamped to 32 (.clamp) or taken modulo 32 (.wrap); the
// shift is exact (vshr of a signed a is arithmetic); .sat clamps the shifted value to the destination type; otherwise
// the low 32 bits are kept.
template <bool DSigned, bool ASigned, bool Left, bool Clamp, bool Sat>
inline uint32_t word(uint32_t a, uint32_t b) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a);
  const unsigned n = Clamp ? (b > 32u ? 32u : unsigned(b)) : unsigned(b & 31u);
  __int128 t = Left ? __int128(x) * (__int128(1) << n) : __int128(x >> n);
  if (Sat) {
    const __int128 lo = DSigned ? -(__int128(1) << 31) : 0, hi = DSigned ? (__int128(1) << 31) - 1 : (__int128(1) << 32) - 1;
    t = t < lo ? lo : t > hi ? hi : t;
  }
  return uint32_t(t);
}

}  // namespace emu::ptx::video_scalar_shift

#endif
