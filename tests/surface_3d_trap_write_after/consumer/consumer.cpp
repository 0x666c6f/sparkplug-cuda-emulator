// One 3D Trap write of the surface_3d_trap_* fixtures (3x2x3 uint32_t) and the memory after the stop. Texels and 16-byte
// guards are in a file mapped MAP_SHARED, so check.py reads every byte after the process has ended.
//   consumer FILE VALUE X Y Z MODE
//     MODE explicit: surf3Dwrite(VALUE, ..., cudaBoundaryModeTrap) at (X bytes, Y, Z); default: the same without a mode;
//     clamp: the same place in Clamp mode; storefirst (control): the Clamp write, then the Trap write
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr int kWidth = 3, kHeight = 2, kDepth = 3, kGuard = 16, kData = kWidth * kHeight * kDepth * 4;
}  // namespace

int main(int argc, char** argv) {
  if (argc != 7) return 2;
  const uint32_t value = uint32_t(std::strtoul(argv[2], nullptr, 16));
  const int x = std::atoi(argv[3]), y = std::atoi(argv[4]), z = std::atoi(argv[5]);
  const char* mode = argv[6];
  const int fd = open(argv[1], O_RDWR);
  struct stat info {};
  if (fd < 0 || fstat(fd, &info) || info.st_size != kData + 2 * kGuard) return 3;
  auto* bytes = static_cast<unsigned char*>(mmap(nullptr, kData + 2 * kGuard, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  close(fd);
  if (bytes == MAP_FAILED) return 3;
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  emu::Surface binding(cudaSurfaceType3D, bytes + kGuard, kData, 4, kWidth, kHeight, kDepth);
  const cudaSurfaceObject_t s = binding.object();
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (!std::strcmp(mode, "explicit")) surf3Dwrite(value, s, x, y, z, cudaBoundaryModeTrap);
    else if (!std::strcmp(mode, "default")) surf3Dwrite(value, s, x, y, z);
    else if (!std::strcmp(mode, "clamp")) surf3Dwrite(value, s, x, y, z, cudaBoundaryModeClamp);
    else if (!std::strcmp(mode, "storefirst")) {
      surf3Dwrite(value, s, x, y, z, cudaBoundaryModeClamp);
      surf3Dwrite(value, s, x, y, z, cudaBoundaryModeTrap);
    }
  });
  return munmap(bytes, kData + 2 * kGuard) ? 3 : 0;
}
