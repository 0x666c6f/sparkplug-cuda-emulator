// SPDX-License-Identifier: Apache-2.0
// The control of surface_schedule_orders: a kernel whose result depends on the schedule. Lane 0 of every warp of every
// block writes its ticket (block * 8 + warp) to texel 0 of one surface; the last writer stays. No order of blocks or
// warps is promised, so orders.py has to see different tickets under different orders. Emulator only.
#include <cstdint>
#include <cstdio>

#include "api.h"
#include "cuda_builtins.h"
#include "surface.h"

__global__ void ticket(cudaSurfaceObject_t s) {
  if (threadIdx.x % 32 == 0) surf1Dwrite(blockIdx.x * 8u + threadIdx.x / 32u, s, 0);
}

int main() {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  uint32_t texel[4] = {};
  emu::Surface s(0x01, texel, sizeof texel, 4, 4);
  const cudaSurfaceObject_t object = s.object();
  emu::run_grid(dim3(16), dim3(96), 0, [&] { ticket(object); });
  std::printf("LAST %u\n", texel[0]);
  return 0;
}
