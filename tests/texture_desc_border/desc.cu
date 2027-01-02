// Texture objects with borderColor with zeros of both signs, NaN, infinities, a large number, numbers that the texels do not hold and a subnormal, on all eight kinds of texels with four channels, each read mode and filter, in arrays and pitched memory: made, given back and read. See ../texture/desc_cases.cuh for the lines.
#include "../texture/desc_cases.cuh"

static void cases() {
  const float colors[][4] = {{0.0f, -0.0f, 0.0f, -0.0f}, {NAN, -NAN, 1.0f, 0.0f}, {INFINITY, -INFINITY, 2.0f, -2.0f}, {1e30f, -1e30f, 65504.5f, 65520.0f}, {0.3f, -0.3f, 0.7f, 1.0f / 3},
                               {1e-40f, -1e-40f, 6e-8f, 3e-5f}, {255.5f, -128.5f, 70000.0f, -40000.0f}, {0.5f, 1.5f, -1.5f, 4294967296.0f}};
  for (const Resource r : {ARRAY, PITCH})
    for (int c = 0; c < 8; c++)
      for (int m = 0; m < 2; m++)
        for (int f = 0; f < 2; f++)
          for (const Kind& k : kKinds) {
            cudaTextureDesc t = plain(cudaAddressModeBorder);
            for (int i = 0; i < 4; i++) t.borderColor[i] = colors[c][i];
            t.readMode = (cudaTextureReadMode)m, t.filterMode = (cudaTextureFilterMode)f;
            char name[40];
            snprintf(name, sizeof name, "border%d/read_mode%d/filter%d", c, m, f);
            one(name, k, 4, r, t);
          }
}
