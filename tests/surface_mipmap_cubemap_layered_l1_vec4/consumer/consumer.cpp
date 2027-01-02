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

constexpr size_t kTargetLevel = 1;
constexpr size_t kTargetCube = 1;
constexpr size_t kTargetFace = 4;  // lf = 10
constexpr int kWriteX = 1;
constexpr int kWriteY = 0;
constexpr uint4 kWriteValue{0xdead0000u, 0xbeef0001u, 0xcafe0002u, 0x7fc00003u};

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint4 sentinel(size_t level, size_t cube, size_t face, size_t cell) {
  const uint32_t base = static_cast<uint32_t>(
      (0x10000000u * (level + 1)) | (0x01000000u * (cube + 1)) |
      (0x00100000u * (face + 1)) | (cell << 8));
  return uint4{base | 0u, base | 1u, base | 2u, base | 3u};
}

struct LevelVec4 {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_texels() const { return side * side; }
  size_t total_texels() const { return side * side * kLayerFaces; }

  cudaError_t copy(std::vector<uint4>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), side * sizeof(uint4), side, side);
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

void write_levels(const std::array<LevelVec4, 2>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint4> got(lv.total_texels());
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint4), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint4, 2> staged_vec4_write(const LevelVec4& target,
                                       int layerface,
                                       int x,
                                       int y,
                                       uint4 replacement) {
  std::vector<uint4> packed(target.total_texels());
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint4, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceTypeCubemapLayered, packed.data(),
                         packed.size() * sizeof(uint4), sizeof(uint4),
                         static_cast<int>(target.side), static_cast<int>(target.side),
                         static_cast<int>(kLayerFaces));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint4));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surfCubemapLayeredread<uint4>(object, byte_x, y, layerface);
      surfCubemapLayeredwrite(replacement, object, byte_x, y, layerface);
      uint4 post{};
      surfCubemapLayeredread(&post, object, byte_x, y, layerface);
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

}  // namespace

int main(int argc, char** argv) {
  enum class Mode { Normal, WrongLayer, WrongLevel };
  Mode mode = Mode::Normal;
  require(argc == 2 || argc == 3,
          "Usage: surface_mipmap_cubemap_layered_l1_vec4_consumer <snap_out> [--wrong-layer|--wrong-level]");
  if (argc == 3) {
    const std::string_view flag(argv[2]);
    if (flag == "--wrong-layer") mode = Mode::WrongLayer;
    else if (flag == "--wrong-level") mode = Mode::WrongLevel;
    else require(false, "Unknown flag");
  }

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<LevelVec4, 2> levels{{{4}, {2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    require(cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && levels[lv].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle) == cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[lv].side && actual_ext.height == levels[lv].side &&
                actual_ext.depth == kLayerFaces && actual_ch.x == 32 && actual_ch.y == 32 &&
                actual_ch.z == 32 && actual_ch.w == 32 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected uint4 layered cubemap metadata");

    std::vector<uint4> init(levels[lv].total_texels());
    for (size_t cube = 0; cube < kCubes; ++cube) {
      for (size_t face = 0; face < kFaces; ++face) {
        const size_t lf = cube * kFaces + face;
        for (size_t cell = 0; cell < levels[lv].face_texels(); ++cell) {
          init[lf * levels[lv].face_texels() + cell] = sentinel(lv, cube, face, cell);
        }
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "Mip levels share handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  write_levels(levels, snap_f);

  const size_t actual_level = (mode == Mode::WrongLevel) ? 0 : kTargetLevel;
  const int actual_lf = static_cast<int>(kTargetCube * kFaces + (mode == Mode::WrongLayer ? 3 : kTargetFace));
  const auto obs = staged_vec4_write(levels[actual_level], actual_lf, kWriteX, kWriteY, kWriteValue);

  std::printf("target level=1 lf=10 (cube=1,face=4) cell=(1,0) "
              "pre=(%08x,%08x,%08x,%08x) post=(%08x,%08x,%08x,%08x)\n",
              obs[0].x, obs[0].y, obs[0].z, obs[0].w,
              obs[1].x, obs[1].y, obs[1].z, obs[1].w);

  write_levels(levels, snap_f);
  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
