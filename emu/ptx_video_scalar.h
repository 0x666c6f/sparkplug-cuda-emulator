// SPDX-License-Identifier: Apache-2.0
// Scalar video add, subtract and absolute difference (PTX ISA 9.5 Section 9.7.17) for tools/inline_ptx.py
// (outside API 1), as a GB10 gives them (tests/ptx_video_scalar_add).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar {

enum Op { add, sub, absdiff };

// vadd, vsub and vabsdiff on whole words without lane selectors: a and b read as 32-bit words by their type,
// combined exactly, clamped to the destination type with .sat and cut to 32 bits without.
template <bool Signed, Op O, bool Sat>
inline uint32_t word(uint32_t a, uint32_t b) {
  const int64_t x = Signed ? int64_t(int32_t(a)) : int64_t(a), y = Signed ? int64_t(int32_t(b)) : int64_t(b);
  int64_t r = O == add ? x + y : x - y;
  if (O == absdiff && r < 0) r = -r;
  if (Sat) {
    const int64_t lo = Signed ? -(int64_t(1) << 31) : 0, hi = Signed ? (int64_t(1) << 31) - 1 : (int64_t(1) << 32) - 1;
    r = r < lo ? lo : r > hi ? hi : r;
  }
  return uint32_t(r);
}

}  // namespace emu::ptx::video_scalar

#endif
