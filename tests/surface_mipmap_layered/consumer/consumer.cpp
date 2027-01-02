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

constexpr size_t kLayers = 3;
constexpr unsigned kFlags = cudaArrayLayered | cudaArraySurfaceLoadStore;

struct TargetWrite {
  size_t level;
  size_t layer;
  int x;
  int y;
  uint32_t value;
};

constexpr std::array<TargetWrite, 2> kSteps{{
    {0, 1, 2, 1, 0xdeadbeefu},
    {1, 2, 1, 1, 0x7fc01234u},
}};

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint32_t sentinel(size_t level, size_t layer, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x00100000u * (layer + 1) + cell);
}

struct LayeredLevel {
  size_t width;
  size_t height;
  size_t layers;
  cudaArray_t handle = nullptr;

  size_t layer_words() const { return width * height; }
  size_t total_words() const { return width * height * layers; }

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), width * sizeof(uint32_t), width, height);
    params.extent = make_cudaExtent(width, height, layers);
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

std::array<uint32_t, 2> staged_layered_round_trip(const LayeredLevel& target,
                                                  size_t layer,
                                                  int x,
                                                  int y,
                                                  uint32_t replacement) {
  // Public cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
  // cudaDestroySurfaceObject are absent in the emulator, so stage only the
  // selected extracted layered level via public cudaMemcpy3D into emu::Surface.
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceType2DLayered, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.width), static_cast<int>(target.height),
                         static_cast<int>(target.layers));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surf2DLayeredread<unsigned>(object, byte_x, y, static_cast<int>(layer));
      surf2DLayeredwrite(replacement, object, byte_x, y, static_cast<int>(layer));
      unsigned post = 0;
      surf2DLayeredread(&post, object, byte_x, y, static_cast<int>(layer));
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
  if (argc == 3) {
    const std::string_view flag(argv[2]);
    if (flag == "--wrong-layer") {
      mode = Mode::WrongLayer;
    } else if (flag == "--wrong-level") {
      mode = Mode::WrongLevel;
    } else {
      require(false, "Usage: surface_mipmap_layered_consumer <snapshot_bin_out> [--wrong-layer|--wrong-level]");
    }
  } else {
    require(argc == 2, "Usage: surface_mipmap_layered_consumer <snapshot_bin_out> [--wrong-layer|--wrong-level]");
  }

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(8, 6, kLayers), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<LayeredLevel, 2> levels{{{8, 6, kLayers}, {4, 3, kLayers}}};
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
    require(actual_ext.width == levels[lv].width && actual_ext.height == levels[lv].height &&
                actual_ext.depth == levels[lv].layers && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected cudaArrayGetInfo metadata");

    std::vector<uint32_t> init(levels[lv].total_words());
    for (size_t layer = 0; layer < levels[lv].layers; ++layer) {
      for (size_t cell = 0; cell < levels[lv].layer_words(); ++cell) {
        init[layer * levels[lv].layer_words() + cell] = sentinel(lv, layer, cell);
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "Layered mip levels share an array handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  for (size_t s = 0; s < kSteps.size(); ++s) {
    const auto& step = kSteps[s];
    size_t actual_level = step.level;
    size_t actual_layer = step.layer;
    if (s == 0 && mode == Mode::WrongLayer) actual_layer = 2;
    if (s == 0 && mode == Mode::WrongLevel) actual_level = 1;

    const auto observed = staged_layered_round_trip(
        levels[actual_level], actual_layer, step.x, step.y, step.value);
    std::printf("step%zu %08x %08x %08x\n", s, observed[0], step.value, observed[1]);
    for (size_t lv = 0; lv < levels.size(); ++lv) {
      std::vector<uint32_t> got(levels[lv].total_words(), 0);
      require(levels[lv].copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
      require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), snap_f) == got.size(),
              "snapshot write failed");
    }
    if (mode != Mode::Normal) break;
  }

  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
