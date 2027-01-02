// Texture objects with maxAnisotropy from 0 to 2^32-1, with point and linear filtering in a level and between levels, in arrays and mipmapped arrays, read with tex2D or tex2DLod and with tex2DGrad: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const unsigned limits[] = {0, 1, 2, 3, 4, 8, 15, 16, 17, 32, 255, 0xFFFFFFFFu};
  const Kind& k = kKinds[6];
  for (const Resource r : {ARRAY, MIPMAP})
    for (const unsigned a : limits)
      for (int f = 0; f < 2; f++)
        for (int mf = 0; mf < 2; mf++)
          for (const bool grads : {false, true}) {
            cudaTextureDesc t = plain();
            t.maxAnisotropy = a, t.filterMode = (cudaTextureFilterMode)f, t.mipmapFilterMode = (cudaTextureFilterMode)mf, t.maxMipmapLevelClamp = kLevels - 1;
            char name[48];
            snprintf(name, sizeof name, "anisotropy%u/filter%d/mip%d/%s", a, f, mf, grads ? "grad" : "plain");
            one(name, k, 4, r, t, grads);
          }
}
