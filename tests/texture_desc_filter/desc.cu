// Texture objects with filterMode: point, linear and two values that are neither, with each read mode, on all eight kinds of texels with one and four channels, in arrays, linear and pitched memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const int filters[] = {cudaFilterModePoint, cudaFilterModeLinear, 2, 9};
  const Resource resources[] = {ARRAY, LINEAR, PITCH};
  for (const Resource r : resources)
    for (int f = 0; f < 4; f++)
      for (int m = 0; m < 2; m++)
        for (int channels : {1, 4})
          for (const Kind& k : kKinds) {
            cudaTextureDesc t = plain();
            t.filterMode = (cudaTextureFilterMode)filters[f], t.readMode = (cudaTextureReadMode)m, t.normalizedCoords = r != LINEAR;
            char name[32];
            snprintf(name, sizeof name, "filter%d/read_mode%d", filters[f], m);
            one(name, k, channels, r, t);
          }
}
