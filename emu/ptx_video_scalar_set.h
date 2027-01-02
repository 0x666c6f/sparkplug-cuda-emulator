// SPDX-License-Identifier: Apache-2.0
// Scalar vset without a secondary operation (PTX ISA 9.5 Section 9.7.17.6) for tools/inline_ptx.py (outside API 1), as
// a GB10 gives it (tests/ptx_video_scalar_set).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_SET_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_SET_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar_set {

enum Cmp { eq, ne, lt, le, gt, ge };

// vset d, a, b with a comparison: a and b are read by their types and compared exactly; d is 1 or 0.
template <bool ASigned, bool BSigned, Cmp C>
inline uint32_t word(uint32_t a, uint32_t b) {
  const int64_t x = ASigned ? int64_t(int32_t(a)) : int64_t(a), y = BSigned ? int64_t(int32_t(b)) : int64_t(b);
  return C == eq ? x == y : C == ne ? x != y : C == lt ? x < y : C == le ? x <= y : C == gt ? x > y : x >= y;
}

}  // namespace emu::ptx::video_scalar_set

#endif
