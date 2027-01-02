// The high-Z Trap write of surface_3d_trap_z_high (GB10 job 863: 3x2x3 uint32_t, x = 4 bytes, y = 1, z = 3), and what
// the surface's memory holds after the stop. Texels and 16-byte guards are in a file mapped MAP_SHARED, so check.py
// reads every byte after the process has ended.
//   consumer FILE explicit    surf3Dwrite(..., cudaBoundaryModeTrap) at z = 3
//   consumer FILE default     surf3Dwrite without a mode (Trap) at z = 3
//   consumer FILE clamp       the same place in Clamp mode: stores at z = 2, as GB10 job 863 did
//   consumer FILE legal       the last legal z = 2 in Trap mode
//   consumer FILE storefirst  control: the Clamp write first, then the Trap write, as an emulator that stores before it refuses
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr int kWidth = 3, kHeight = 2, kDepth = 3, kGuard = 16, kData = kWidth * kHeight * kDepth * 4;
constexpr int kX = 4, kY = 1, kZ = 3;
constexpr uint32_t kValue = 0xC0DEF00Du;
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const char* mode = argv[2];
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
    if (!std::strcmp(mode, "explicit")) surf3Dwrite(kValue, s, kX, kY, kZ, cudaBoundaryModeTrap);
    else if (!std::strcmp(mode, "default")) surf3Dwrite(kValue, s, kX, kY, kZ);
    else if (!std::strcmp(mode, "clamp")) surf3Dwrite(kValue, s, kX, kY, kZ, cudaBoundaryModeClamp);
    else if (!std::strcmp(mode, "legal")) surf3Dwrite(kValue, s, kX, kY, kZ - 1, cudaBoundaryModeTrap);
    else if (!std::strcmp(mode, "storefirst")) {
      surf3Dwrite(kValue, s, kX, kY, kZ, cudaBoundaryModeClamp);
      surf3Dwrite(kValue, s, kX, kY, kZ, cudaBoundaryModeTrap);
    }
  });
  return munmap(bytes, kData + 2 * kGuard) ? 3 : 0;
}
