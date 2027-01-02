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

constexpr size_t kCubes = 2;
constexpr size_t kFaces = 6;
constexpr size_t kLayerFaces = kCubes * kFaces;  // 12
constexpr unsigned kFlags = cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore;

struct TargetWrite {
  size_t level;
  size_t cube;
  size_t face;
  int x;
  int y;
  uint32_t value;
};

constexpr std::array<TargetWrite, 2> kSteps{{
    {0, 0, 2, 2, 1, 0xdeadbeefu},
    {0, 1, 2, 2, 1, 0x7fc01234u},
}};

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint32_t sentinel(size_t level, size_t cube, size_t face, size_t cell) {
  return static_cast<uint32_t>(
      0x10000000u * (level + 1) + 0x01000000u * (cube + 1) + 0x00100000u * (face + 1) + cell);
}

struct LayeredCubemapLevel {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_words() const { return side * side; }
  size_t total_words() const { return side * side * kLayerFaces; }

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), side * sizeof(uint32_t), side, side);
    params.extent = make_cudaExtent(side, side, kLayerFaces);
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

void write_levels(const std::array<LayeredCubemapLevel, 2>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint32_t> got(lv.total_words(), 0);
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint32_t, 2> staged_cubemap_layered_round_trip(const LayeredCubemapLevel& target,
                                                          size_t cube,
                                                          size_t face,
                                                          int x,
                                                          int y,
                                                          uint32_t replacement) {
  // Public cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
  // cudaDestroySurfaceObject are absent in the emulator, so stage only the
  // selected extracted layered cubemap level via public cudaMemcpy3D into emu::Surface.
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  const int layerface = static_cast<int>(cube * kFaces + face);
  {
    emu::Surface surface(cudaSurfaceTypeCubemapLayered, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.side), static_cast<int>(target.side),
                         static_cast<int>(kLayerFaces));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surfCubemapLayeredread<unsigned>(object, byte_x, y, layerface);
      surfCubemapLayeredwrite(replacement, object, byte_x, y, layerface);
      unsigned post = 0;
      surfCubemapLayeredread(&post, object, byte_x, y, layerface);
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--wrong-stride"),
          "Usage: surface_mipmap_cubemap_layered_consumer <snapshot_bin_out> [--wrong-stride]");
  const bool wrong_stride = argc == 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<LayeredCubemapLevel, 2> levels{{{4}, {2}}};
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
                actual_ext.depth == kLayerFaces && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected cudaArrayGetInfo metadata");

    std::vector<uint32_t> init(levels[lv].total_words());
    for (size_t cube = 0; cube < kCubes; ++cube) {
      for (size_t face = 0; face < kFaces; ++face) {
        const size_t lf = cube * kFaces + face;
        for (size_t cell = 0; cell < levels[lv].face_words(); ++cell) {
          init[lf * levels[lv].face_words() + cell] = sentinel(lv, cube, face, cell);
        }
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "Layered cubemap mip levels share an array handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  // Snapshot 0: initial 240 words
  write_levels(levels, snap_f);

  for (size_t s = 0; s < kSteps.size(); ++s) {
    const auto& step = kSteps[s];
    const size_t actual_cube = (wrong_stride && s == 1) ? 0 : step.cube;
    const auto obs = staged_cubemap_layered_round_trip(
        levels[step.level], actual_cube, step.face, step.x, step.y, step.value);
    std::printf("step%zu %08x %08x %08x\n", s, obs[0], step.value, obs[1]);
    write_levels(levels, snap_f);
  }

  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
