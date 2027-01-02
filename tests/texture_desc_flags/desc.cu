// Texture objects with normalizedCoords, disableTrilinearOptimization and seamlessCubemap as 0, 1 and other numbers, in arrays, cubemaps and linear memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const int normalized[] = {0, 1, 2, -1, 255};
  const Kind& k = kKinds[2];
  for (const Resource r : {ARRAY, CUBE, LINEAR})
    for (int n = 0; n < 5; n++)
      for (int d : {0, 1, 3})
        for (int s : {0, 1, 2}) {
          cudaTextureDesc t = plain();
          t.normalizedCoords = normalized[n], t.disableTrilinearOptimization = d, t.seamlessCubemap = s;
          t.readMode = cudaReadModeNormalizedFloat, t.filterMode = cudaFilterModeLinear;
          char name[48];
          snprintf(name, sizeof name, "normalized%d/trilinear%d/seamless%d", normalized[n], d, s);
          one(name, k, 1, r, t);
        }
}
