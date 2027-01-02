// Texture objects with sRGB: 0, 1 and other numbers, with each read mode and filter, on all eight kinds of texels with one, two and four channels, in arrays and linear memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const int values[] = {0, 1, 2, -1};
  for (const Resource r : {ARRAY, LINEAR})
    for (int s = 0; s < 4; s++)
      for (int m = 0; m < 2; m++)
        for (int f = 0; f < 2; f++)
          for (int channels : {1, 2, 4})
            for (const Kind& k : kKinds) {
              cudaTextureDesc t = plain(cudaAddressModeBorder);
              const float color[4] = {0.3f, 0.5f, 1.0f, 0.0f};
              for (int i = 0; i < 4; i++) t.borderColor[i] = color[i];
              t.sRGB = values[s], t.readMode = (cudaTextureReadMode)m, t.filterMode = (cudaTextureFilterMode)f, t.normalizedCoords = r != LINEAR;
              char name[40];
              snprintf(name, sizeof name, "srgb%d/read_mode%d/filter%d", values[s], m, f);
              one(name, k, channels, r, t);
            }
}
