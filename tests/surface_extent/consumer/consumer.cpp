// emu::surface::extent over the same nine surfaces as capture.cu, printed in its format.
#include <cstdio>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"

namespace {
struct Shape { const char* name; int kind, element, w, h, d; };
// Depth is the number of layers, or of layer-faces for cubemaps, for the layered kinds: emu::Surface's convention.
const Shape kShapes[] = {
    {"1d", cudaSurfaceType1D, 4, 5, 1, 1},           {"1d16", cudaSurfaceType1D, 16, 5, 1, 1},
    {"2d", cudaSurfaceType2D, 4, 5, 3, 1},           {"2d16", cudaSurfaceType2D, 16, 5, 3, 1},
    {"3d", cudaSurfaceType3D, 4, 5, 3, 4},           {"a1d", cudaSurfaceType1DLayered, 4, 5, 1, 3},
    {"a2d", cudaSurfaceType2DLayered, 4, 5, 3, 4},   {"cube", cudaSurfaceTypeCubemap, 4, 4, 4, 6},
    {"acube", cudaSurfaceTypeCubemapLayered, 4, 4, 4, 12},
};
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  static unsigned char storage[16 * 5 * 3 * 12];
  if (argc == 2 && !strcmp(argv[1], "expired")) {
    cudaSurfaceObject_t old;
    {
      emu::Surface gone(cudaSurfaceType1D, storage, sizeof storage, 4, 5);
      old = gone.object();
    }
    unsigned w, h, d;
    emu::run_grid(1, 32, 0, [&] { if (threadIdx.x == 0) emu::surface::extent(old, w, h, d); });
    return 0;  // not reached: the call stops
  }
  for (const Shape& s : kShapes) {
    emu::Surface binding(s.kind, storage, sizeof storage, s.element, s.w, s.h, s.d);
    unsigned w = 0xDEADBEEFu, h = 0xDEADBEEFu, d = 0xDEADBEEFu;
    emu::run_grid(1, 32, 0, [&] { if (threadIdx.x == 0) emu::surface::extent(binding.object(), w, h, d); });
    std::printf("shape=%s width=%u height=%u depth=%u\n", s.name, w, h, d);
  }
  return 0;
}
