// SPDX-License-Identifier: Apache-2.0
// What tools/inline_ptx.py calls for tex and tld4 of PTX, over the texture objects of texture.h. Not for use by hand. docs/INLINE_PTX.md has the rules.
#ifndef CUDA_EMU_PTX_TEXTURE_H
#define CUDA_EMU_PTX_TEXTURE_H

#include "cuda_emu.h"
#include "cuda_fp16.h"
#include "texture.h"

namespace emu::ptx::texture {
using emu::Detail;
using emu::Shape;
struct Words {
  uint32_t word[4];
  uint16_t half[4];  // .f16: each word as FP32, to nearest even
  bool resident;
};

/* The layer, the texel of Fetch or the component of Gather is in `layer`. The gradients are for one, two or three dimensions. An offset in texels,
 * and with `whole` the coordinates `texel` in place of `at` (tests/ptx_texture_forms). */
inline Words read(uint64_t object, Shape shape, Detail detail, int32_t layer, const float (&at)[3], float level, const float (&dx)[3], const float (&dy)[3],
                  const int32_t (&offset)[3], bool whole = false, const int32_t (&texel)[3] = {0, 0, 0}) {
  running_lane();
  TextureRead r;
  r.shape = shape, r.detail = detail, r.layer = layer, r.level = level, r.whole = whole;
  for (int i = 0; i < 3; ++i) r.at[i] = at[i], r.dx[i] = dx[i], r.dy[i] = dy[i], r.offset[i] = offset[i], r.texel[i] = texel[i];
  if (whole && shape == Shape::D1 && detail == Detail::Level) {
    /* On a GB10 this reads linear memory as tex1Dfetch, but a place below 0 gives the first texel and the level does not count (gpuq 2975, 2976 and
     * 2980); above the end it was not measured. texture.cpp gives 0, so it stops here until the texture engine has that. */
    cudaResourceDesc resource;
    if (cudaGetTextureObjectResourceDesc(&resource, object) == cudaSuccess && resource.resType == cudaResourceTypeLinear)
      stop("tex.level.1d with whole coordinates on linear memory is not there");
  }
  const Texel t = read_texture(object, r);
  Words w;
  for (int i = 0; i < 4; ++i) w.word[i] = t.word[i], w.half[i] = bits<uint16_t>(__float2half_rn(bits<float>(t.word[i])));
  w.resident = t.resident;
  return w;
}
}  // namespace emu::ptx::texture

#endif
