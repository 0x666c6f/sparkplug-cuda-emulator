// The Trap writes of surface_2d_trap_y_high_write (GB10 job 2341, 4x3 uint32_t) and the memory after the stop. The texels
// and 16-byte guards are in a file mapped MAP_SHARED, so check.py reads every byte after the process has ended. The
// kernels are the fixture's own (../../surface_2d_trap_y_high_write/probe.cuh).
//   consumer FILE PROBE MODE
//     MODE trap: write_kernel<Trap> at probe PROBE (0-2); clamp: the same write in Clamp mode;
//     storefirst (control): the Clamp write, then the Trap write
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

#include "../../surface_2d_trap_y_high_write/probe.cuh"

namespace {
constexpr int kGuard = 16, kData = kCells * 4;
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const int probe = std::atoi(argv[2]);
  const char* mode = argv[3];
  if (probe < 0 || probe >= kProbes) return 2;
  const int fd = open(argv[1], O_RDWR);
  struct stat info {};
  if (fd < 0 || fstat(fd, &info) || info.st_size != kData + 2 * kGuard) return 3;
  auto* bytes = static_cast<unsigned char*>(mmap(nullptr, kData + 2 * kGuard, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  close(fd);
  if (bytes == MAP_FAILED) return 3;
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  emu::Surface binding(cudaSurfaceType2D, bytes + kGuard, kData, kStep, kWidth, kHeight, 1);
  const cudaSurfaceObject_t s = binding.object();
  const int x = kProbeX[probe], y = kProbeY[probe];
  const uint32_t value = store_word(probe);
  auto trap = [&] { emu::run_grid(1, 32, 0, [&] { write_kernel<cudaBoundaryModeTrap>(s, x, y, value); }); };
  auto clamp = [&] { emu::run_grid(1, 32, 0, [&] { write_kernel<cudaBoundaryModeClamp>(s, x, y, value); }); };
  if (!std::strcmp(mode, "trap")) trap();
  else if (!std::strcmp(mode, "clamp")) clamp();
  else if (!std::strcmp(mode, "storefirst")) clamp(), trap();
  else return 2;
  return munmap(bytes, kData + 2 * kGuard) ? 3 : 0;
}
