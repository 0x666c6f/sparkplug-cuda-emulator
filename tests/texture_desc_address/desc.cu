// Texture objects with addressMode: wrap, clamp, mirror, border and two values that are none of them, on x and on y apart, with normalizedCoords 0, 1 and 2, in arrays, pitched and linear memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const int modes[] = {0, 1, 2, 3, 4, 77};
  const Kind& k = kKinds[0];
  for (const Resource r : {ARRAY, PITCH, LINEAR})
    for (int x = 0; x < 6; x++)
      for (int y = 0; y < 6; y++)
        for (int n : {0, 1, 2}) {
          cudaTextureDesc t = plain();
          t.addressMode[0] = (cudaTextureAddressMode)modes[x], t.addressMode[1] = (cudaTextureAddressMode)modes[y];
          t.normalizedCoords = n, t.readMode = cudaReadModeNormalizedFloat, t.filterMode = cudaFilterModeLinear;
          for (int i = 0; i < 4; i++) t.borderColor[i] = 0.25f * i;
          char name[40];
          snprintf(name, sizeof name, "address%d-%d/normalized%d", modes[x], modes[y], n);
          one(name, k, 4, r, t);
        }
}
