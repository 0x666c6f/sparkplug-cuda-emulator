// Texture objects with readMode: element type, normalized float and two values that are neither, on all eight kinds of texels with one, two and four channels, in arrays, linear and pitched memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const int modes[] = {cudaReadModeElementType, cudaReadModeNormalizedFloat, 2, 255};
  const Resource resources[] = {ARRAY, LINEAR, PITCH};
  for (const Resource r : resources)
    for (int m = 0; m < 4; m++)
      for (int channels : {1, 2, 4})
        for (const Kind& k : kKinds) {
          cudaTextureDesc t = plain();
          t.readMode = (cudaTextureReadMode)modes[m];
          t.normalizedCoords = r != LINEAR;
          char name[32];
          snprintf(name, sizeof name, "read_mode%d", modes[m]);
          one(name, k, channels, r, t);
        }
}
