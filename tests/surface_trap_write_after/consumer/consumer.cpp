// A Trap write outside a surface, and what the surface's memory holds after the stop. The memory is a file mapped
// MAP_SHARED, so check.py reads every byte after the process has ended.
//   consumer FILE SHAPE X Y Z clean       one surf*write in Trap mode at (X bytes, Y, Z) of shape SHAPE (0..6)
//   consumer FILE SHAPE X Y Z storefirst  control: the same write in Clamp mode first (it stores at the edge), then the
//                                         Trap write, as an emulator that stores before it refuses would leave memory
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"

#include "../shapes.h"

namespace {
template <cudaSurfaceBoundaryMode mode>
void write(int shape, cudaSurfaceObject_t s, int x, int y, int z) {
  const uint32_t v = kValue;
  switch (kShapes[shape].kind) {
    case 0x01: surf1Dwrite(v, s, x, mode); break;
    case 0x02: surf2Dwrite(v, s, x, y, mode); break;
    case 0x03: surf3Dwrite(v, s, x, y, z, mode); break;
    case 0xF1: surf1DLayeredwrite(v, s, x, z, mode); break;
    case 0xF2: surf2DLayeredwrite(v, s, x, y, z, mode); break;
    case 0x0C: surfCubemapwrite(v, s, x, y, z, mode); break;
    default: surfCubemapLayeredwrite(v, s, x, y, z, mode); break;
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 7) return 2;
  const int shape = std::atoi(argv[2]), x = std::atoi(argv[3]), y = std::atoi(argv[4]), z = std::atoi(argv[5]);
  const bool store_first = !std::strcmp(argv[6], "storefirst");
  if (shape < 0 || shape >= kShapeCount || (!store_first && std::strcmp(argv[6], "clean"))) return 2;
  const Shape& S = kShapes[shape];
  const int data = backing_bytes(S), total = data + 2 * kGuard;
  const int fd = open(argv[1], O_RDWR);
  struct stat info {};
  if (fd < 0 || fstat(fd, &info) || info.st_size != total) return 3;
  auto* bytes = static_cast<unsigned char*>(mmap(nullptr, size_t(total), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  close(fd);
  if (bytes == MAP_FAILED) return 3;
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  emu::Surface binding(S.kind, bytes + kGuard, size_t(data), 4, S.w, S.h, S.d);
  const cudaSurfaceObject_t object = binding.object();
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (store_first) write<cudaBoundaryModeClamp>(shape, object, x, y, z);
    write<cudaBoundaryModeTrap>(shape, object, x, y, z);
  });
  return munmap(bytes, size_t(total)) ? 3 : 0;
}
