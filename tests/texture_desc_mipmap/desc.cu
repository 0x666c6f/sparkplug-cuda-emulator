// Texture objects with mipmapFilterMode (point, linear, 2), mipmapLevelBias, minMipmapLevelClamp and maxMipmapLevelClamp at their edges (negative, past the levels, NaN, infinities, the lowest over the highest), in mipmapped arrays and in arrays: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const float biases[] = {0.0f, -1.5f, 2.25f, NAN, INFINITY, -INFINITY, 1e30f};
  const float lows[] = {0.0f, -1.0f, 0.5f, NAN, 10.0f};
  const float highs[] = {3.0f, 0.0f, -1.0f, NAN, 100.0f};
  const Kind& k = kKinds[7];
  for (const Resource r : {MIPMAP, ARRAY})
    for (int mf : {0, 1, 2})
      for (int b = 0; b < 7; b++)
        for (int lo = 0; lo < 5; lo++)
          for (int hi = 0; hi < 5; hi += (r == ARRAY ? 4 : 1)) {
            cudaTextureDesc t = plain();
            t.filterMode = cudaFilterModeLinear, t.mipmapFilterMode = (cudaTextureFilterMode)mf;
            t.mipmapLevelBias = biases[b], t.minMipmapLevelClamp = lows[lo], t.maxMipmapLevelClamp = highs[hi];
            char name[48];
            snprintf(name, sizeof name, "mip%d/bias%d/low%d/high%d", mf, b, lo, hi);
            one(name, k, 2, r, t);
          }
}
