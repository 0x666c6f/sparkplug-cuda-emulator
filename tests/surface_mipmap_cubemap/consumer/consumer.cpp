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

constexpr size_t kFaces = 6;
constexpr unsigned kFlags = cudaArrayCubemap | cudaArraySurfaceLoadStore;
constexpr size_t kTargetLevel = 0;
constexpr size_t kTargetFace = 3;
constexpr size_t kSwappedFace = 4;
constexpr int kWriteX = 2;
constexpr int kWriteY = 1;
constexpr uint32_t kWriteValue = 0xdeadbeefu;

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint32_t sentinel(size_t level, size_t face, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (face + 1) + cell);
}

struct CubemapLevel {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_words() const { return side * side; }
  size_t total_words() const { return side * side * kFaces; }

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), side * sizeof(uint32_t), side, side);
    params.extent = make_cudaExtent(side, side, kFaces);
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

void write_levels(const std::array<CubemapLevel, 2>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint32_t> got(lv.total_words(), 0);
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint32_t, 2> staged_cubemap_round_trip(const CubemapLevel& target,
                                                  size_t face,
                                                  int x,
                                                  int y,
                                                  uint32_t replacement) {
  // Public cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
  // cudaDestroySurfaceObject are absent in the emulator, so stage only the
  // selected extracted cubemap level via public cudaMemcpy3D into emu::Surface.
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceTypeCubemap, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.side), static_cast<int>(target.side),
                         static_cast<int>(kFaces));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surfCubemapread<unsigned>(object, byte_x, y, static_cast<int>(face));
      surfCubemapwrite(replacement, object, byte_x, y, static_cast<int>(face));
      unsigned post = 0;
      surfCubemapread(&post, object, byte_x, y, static_cast<int>(face));
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--swapped-face"),
          "Usage: surface_mipmap_cubemap_consumer <snapshot_bin_out> [--swapped-face]");
  const bool swapped_face = argc == 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(4, 4, kFaces), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<CubemapLevel, 2> levels{{{4}, {2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    require(cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && levels[lv].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaArray_t repeated = nullptr;
    require(cudaGetMipmappedArrayLevel(&repeated, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && repeated == levels[lv].handle,
            "Repeated cudaGetMipmappedArrayLevel handle mismatch");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle) ==
                cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[lv].side && actual_ext.height == levels[lv].side &&
                actual_ext.depth == kFaces && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected cudaArrayGetInfo metadata");

    std::vector<uint32_t> init(levels[lv].total_words());
    for (size_t face = 0; face < kFaces; ++face) {
      for (size_t cell = 0; cell < levels[lv].face_words(); ++cell) {
        init[face * levels[lv].face_words() + cell] = sentinel(lv, face, cell);
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "Cubemap mip levels share an array handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  // Snapshot 0: initial 120 words
  write_levels(levels, snap_f);

  const size_t actual_face = swapped_face ? kSwappedFace : kTargetFace;
  const auto obs = staged_cubemap_round_trip(
      levels[kTargetLevel], actual_face, kWriteX, kWriteY, kWriteValue);
  std::printf("target %08x %08x %08x\n", obs[0], kWriteValue, obs[1]);

  // Snapshot 1: post-write 120 words
  write_levels(levels, snap_f);

  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
