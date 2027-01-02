#ifndef CUDA_EMULATOR_SURFACE_H
#define CUDA_EMULATOR_SURFACE_H

#include <stddef.h>
#include "surface_types.h"

namespace emu {

// Non-owning binding. Keep the packed bytes and the binding alive until all launches finish.
// Height and depth are one for unused axes. Depth counts layers or faces for arrays and cubes.
class Surface {
 public:
  Surface(int kind, void* data, size_t capacity, int element_bytes, int width, int height = 1, int depth = 1);
  ~Surface();
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  cudaSurfaceObject_t object() const { return id_; }

 private:
  cudaSurfaceObject_t id_;
};

namespace surface {
void transfer(cudaSurfaceObject_t object, int kind, int x, int y, int z, cudaSurfaceBoundaryMode mode,
              void* value, size_t bytes, bool write);
// What suq.width, suq.height and suq.depth of PTX give on a GB10: elements, and 0 for an axis the kind lacks.
// A 1D layered surface has its layers in the height, a 2D layered or cubemap surface its layers or faces in the depth.
void extent(cudaSurfaceObject_t object, unsigned& width, unsigned& height, unsigned& depth);
}  // namespace surface
}  // namespace emu

#endif
