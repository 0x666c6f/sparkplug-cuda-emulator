// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

// The runtime headers first: cuda_builtins.h makes gridDim and blockDim macros.
#include "cuda_runtime_api.h"
#include "texture_types.h"
#include "api.h"
#include "cuda_builtins.h"

namespace {

constexpr unsigned kFlags = cudaArraySurfaceLoadStore;
constexpr size_t kTargetLevel = 1;
constexpr size_t kWrongLevel = 2;
constexpr int kWriteX = 3;
constexpr uint2 kWriteValue{0xdead0001u, 0xbeef0002u};

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint2 sentinel(size_t level, size_t x) {
  const uint32_t base = static_cast<uint32_t>((0x10000000u * (level + 1)) | (x << 4));
  return uint2{base | 0u, base | 1u};
}

struct Level1D {
  size_t width;
  cudaArray_t handle = nullptr;

  cudaError_t copy(std::vector<uint2>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(host.data(), width * sizeof(uint2), width, 1);
    params.extent = make_cudaExtent(width, 1, 1);
    params.kind = direction;
    if (direction == cudaMemcpyHostToDevice) {
      params.srcPtr = host_ptr;
      params.dstArray = handle;
    } else {
      params.srcArray = handle;
      params.dstPtr = host_ptr;
    }
    return cudaMemcpy3D(&params);
  }
};

void write_levels(const std::array<Level1D, 3>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint2> got(lv.width);
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint2), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint2, 6> staged_1d_write_and_boundaries(const Level1D& target,
                                                    int x,
                                                    uint2 replacement,
                                                    bool run_boundaries) {
  std::vector<uint2> packed(target.width);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint2, 6> obs{};
  {
    emu::Surface surface(cudaSurfaceType1D, packed.data(),
                         packed.size() * sizeof(uint2), sizeof(uint2),
                         static_cast<int>(target.width), 1, 1);
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint2));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      obs[0] = surf1Dread<uint2>(object, byte_x, cudaBoundaryModeTrap);
      surf1Dwrite(replacement, object, byte_x, cudaBoundaryModeTrap);
      uint2 post{};
      surf1Dread(&post, object, byte_x, cudaBoundaryModeTrap);
      obs[1] = post;
      if (run_boundaries) {
        obs[2] = surf1Dread<uint2>(object, -1 * 8, cudaBoundaryModeZero);
        obs[3] = surf1Dread<uint2>(object, 8 * 8, cudaBoundaryModeZero);
        surf1Dwrite(uint2{0xbad00001u, 0xbad00002u}, object, -1 * 8, cudaBoundaryModeZero);
        surf1Dwrite(uint2{0xbad00003u, 0xbad00004u}, object, 8 * 8, cudaBoundaryModeZero);
        obs[4] = surf1Dread<uint2>(object, -1 * 8, cudaBoundaryModeClamp);
        obs[5] = surf1Dread<uint2>(object, 8 * 8, cudaBoundaryModeClamp);
      }
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return obs;
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--wrong-level"),
          "Usage: surface_mipmap_1d_consumer <snap_out> [--wrong-level]");
  const bool wrong_level = argc == 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(16, 0, 0), 3, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<Level1D, 3> levels{{{16}, {8}, {4}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    require(cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && levels[lv].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle) == cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[lv].width && actual_ext.height == 0 && actual_ext.depth == 0 &&
                actual_ch.x == 32 && actual_ch.y == 32 && actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected 1D mip level metadata");

    std::vector<uint2> init(levels[lv].width);
    for (size_t x = 0; x < levels[lv].width; ++x) init[x] = sentinel(lv, x);
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle && levels[1].handle != levels[2].handle &&
              levels[0].handle != levels[2].handle,
          "Mip levels share handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  write_levels(levels, snap_f);

  const size_t actual_level = wrong_level ? kWrongLevel : kTargetLevel;
  const auto obs = staged_1d_write_and_boundaries(
      levels[actual_level], kWriteX, kWriteValue, !wrong_level);

  std::printf("target level=1 x=3 pre=(%08x,%08x) post=(%08x,%08x) "
              "zero=((%08x,%08x),(%08x,%08x)) clamp=((%08x,%08x),(%08x,%08x))\n",
              obs[0].x, obs[0].y, obs[1].x, obs[1].y,
              obs[2].x, obs[2].y, obs[3].x, obs[3].y,
              obs[4].x, obs[4].y, obs[5].x, obs[5].y);

  write_levels(levels, snap_f);
  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
