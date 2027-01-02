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

constexpr int kWriteX = 1;
constexpr int kWriteY = 1;
constexpr unsigned kFlags = cudaArraySurfaceLoadStore;
constexpr std::array<uint32_t, 2> kWrites{0xdeadbeefu, 0x7fc01234u};

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

struct Level {
  size_t width;
  size_t height;
  cudaArray_t handle = nullptr;

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), width * sizeof(uint32_t), width, height);
    params.extent = make_cudaExtent(width, height, 1);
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

std::array<uint32_t, 2> staged_surface_round_trip(const Level& target, uint32_t replacement) {
  // Public cudaCreateSurfaceObject / cudaGetSurfaceObjectResourceDesc /
  // cudaDestroySurfaceObject are absent in the emulator, so stage only the
  // selected extracted level via public cudaMemcpy3D into emu::Surface.
  std::vector<uint32_t> packed(target.width * target.height);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceType2D, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         target.width, target.height);
    const auto object = surface.object();
    const int byte_x = kWriteX * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surf2Dread<unsigned>(object, byte_x, kWriteY);
      surf2Dwrite(replacement, object, byte_x, kWriteY);
      unsigned post = 0;
      surf2Dread(&post, object, byte_x, kWriteY);
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--wrong-level"),
          "Usage: surface_mipmap_levels_consumer <snapshot_bin_out> [--wrong-level]");
  const bool wrong_level = argc == 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(8, 6, 0), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");

  std::array<Level, 2> levels{{{8, 6}, {4, 3}}};
  for (size_t i = 0; i < levels.size(); ++i) {
    require(cudaGetMipmappedArrayLevel(&levels[i].handle, mipmap, static_cast<unsigned>(i)) ==
                cudaSuccess && levels[i].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaArray_t repeated = nullptr;
    require(cudaGetMipmappedArrayLevel(&repeated, mipmap, static_cast<unsigned>(i)) ==
                cudaSuccess && repeated == levels[i].handle,
            "Repeated cudaGetMipmappedArrayLevel handle mismatch");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[i].handle) ==
                cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[i].width && actual_ext.height == levels[i].height &&
                actual_ext.depth == 0 && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected cudaArrayGetInfo metadata");

    std::vector<uint32_t> init(levels[i].width * levels[i].height);
    for (size_t cell = 0; cell < init.size(); ++cell) {
      init[cell] = static_cast<uint32_t>(0x11000000u * (i + 1) + cell);
    }
    require(levels[i].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "Mip levels share an array handle");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  for (size_t step = 0; step < levels.size(); ++step) {
    const size_t target_level = wrong_level && step == 0 ? 1 : step;
    const auto observed = staged_surface_round_trip(levels[target_level], kWrites[step]);
    std::printf("step%zu %08x %08x %08x\n", step, observed[0], kWrites[step], observed[1]);
    for (size_t lv = 0; lv < levels.size(); ++lv) {
      std::vector<uint32_t> got(levels[lv].width * levels[lv].height, 0);
      require(levels[lv].copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
      require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), snap_f) == got.size(),
              "snapshot write failed");
    }
    if (wrong_level) break;
  }

  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
