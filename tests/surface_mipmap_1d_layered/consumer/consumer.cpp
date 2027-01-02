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

constexpr size_t kLayers = 4;
constexpr unsigned kFlags = cudaArrayLayered | cudaArraySurfaceLoadStore;

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint32_t sentinel(size_t level, size_t layer, size_t x) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (layer + 1) + x);
}

struct Level1DLayered {
  size_t width;
  cudaArray_t handle = nullptr;

  size_t total_words() const { return width * kLayers; }

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(host.data(), width * sizeof(uint32_t), width, 1);
    params.extent = make_cudaExtent(width, 1, kLayers);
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

void write_levels(const std::array<Level1DLayered, 2>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint32_t> got(lv.total_words(), 0);
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint32_t, 2> staged_1d_layered_write(const Level1DLayered& target,
                                                int x,
                                                int layer,
                                                uint32_t replacement) {
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceType1DLayered, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.width), 1, static_cast<int>(kLayers));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surf1DLayeredread<unsigned>(object, byte_x, layer);
      surf1DLayeredwrite(replacement, object, byte_x, layer);
      unsigned post = 0;
      surf1DLayeredread(&post, object, byte_x, layer);
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--wrong-layer"),
          "Usage: surface_mipmap_1d_layered_consumer <snapshot_bin_out> [--wrong-layer]");
  const bool wrong_layer = argc == 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(8, 0, kLayers), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<Level1DLayered, 2> levels{{{8}, {4}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    require(cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && levels[lv].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle) == cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[lv].width && actual_ext.height == 0 &&
                actual_ext.depth == kLayers && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected 1D layered mip level metadata");

    std::vector<uint32_t> init(levels[lv].total_words());
    for (size_t layer = 0; layer < kLayers; ++layer) {
      for (size_t x = 0; x < levels[lv].width; ++x) {
        init[layer * levels[lv].width + x] = sentinel(lv, layer, x);
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "1D layered mip levels share an array handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  write_levels(levels, snap_f);

  const auto o_l0_first = staged_1d_layered_write(levels[0], 2, 0, 0xdead0000u);
  const auto o_l0_last = staged_1d_layered_write(levels[0], 5, wrong_layer ? 2 : 3, 0xbeef0003u);
  const auto o_l1_first = staged_1d_layered_write(levels[1], 1, 0, 0xcafe0000u);
  const auto o_l1_last = staged_1d_layered_write(levels[1], 2, 3, 0x7fc00003u);

  std::printf("writes l0_first=(%08x->%08x) l0_last=(%08x->%08x) l1_first=(%08x->%08x) l1_last=(%08x->%08x)\n",
              o_l0_first[0], o_l0_first[1], o_l0_last[0], o_l0_last[1],
              o_l1_first[0], o_l1_first[1], o_l1_last[0], o_l1_last[1]);

  write_levels(levels, snap_f);
  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
