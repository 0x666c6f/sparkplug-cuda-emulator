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

void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(2);
  }
}

uint32_t sentinel(size_t level, size_t z, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (z + 1) + cell);
}

struct Level3D {
  size_t width;
  size_t height;
  size_t depth;
  cudaArray_t handle = nullptr;

  size_t slice_words() const { return width * height; }
  size_t total_words() const { return width * height * depth; }

  cudaError_t copy(std::vector<uint32_t>& host, cudaMemcpyKind direction) const {
    cudaMemcpy3DParms params{};
    const auto host_ptr = make_cudaPitchedPtr(
        host.data(), width * sizeof(uint32_t), width, height);
    params.extent = make_cudaExtent(width, height, depth);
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

void write_levels(const std::array<Level3D, 2>& levels, FILE* f) {
  for (const auto& lv : levels) {
    std::vector<uint32_t> got(lv.total_words(), 0);
    require(lv.copy(got, cudaMemcpyDeviceToHost) == cudaSuccess, "snapshot D2H failed");
    require(std::fwrite(got.data(), sizeof(uint32_t), got.size(), f) == got.size(),
            "snapshot fwrite failed");
  }
}

std::array<uint32_t, 2> staged_3d_write(const Level3D& target,
                                        int x,
                                        int y,
                                        int z,
                                        uint32_t replacement,
                                        cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "stage D2H failed");
  std::array<uint32_t, 2> observed{};
  {
    emu::Surface surface(cudaSurfaceType3D, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.width), static_cast<int>(target.height),
                         static_cast<int>(target.depth));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      observed[0] = surf3Dread<unsigned>(object, byte_x, y, z, mode);
      surf3Dwrite(replacement, object, byte_x, y, z, mode);
      unsigned post = 0;
      surf3Dread(&post, object, byte_x, y, z, mode);
      observed[1] = post;
    });
  }
  require(target.copy(packed, cudaMemcpyHostToDevice) == cudaSuccess, "stage H2D failed");
  return observed;
}

uint32_t staged_3d_read(const Level3D& target,
                        int x,
                        int y,
                        int z,
                        cudaSurfaceBoundaryMode mode) {
  std::vector<uint32_t> packed(target.total_words(), 0);
  require(target.copy(packed, cudaMemcpyDeviceToHost) == cudaSuccess, "read stage D2H failed");
  uint32_t out = 0x55555555u;
  {
    emu::Surface surface(cudaSurfaceType3D, packed.data(),
                         packed.size() * sizeof(uint32_t), sizeof(uint32_t),
                         static_cast<int>(target.width), static_cast<int>(target.height),
                         static_cast<int>(target.depth));
    const auto object = surface.object();
    const int byte_x = x * static_cast<int>(sizeof(uint32_t));
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x != 0) return;
      out = surf3Dread<unsigned>(object, byte_x, y, z, mode);
    });
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  enum class Mode { Normal, WrongStride, TrapUnder, TrapOver };
  Mode mode = Mode::Normal;
  require(argc == 2 || argc == 3,
          "Usage: surface_mipmap_3d_consumer <snapshot_bin_out> [--wrong-slice-stride|--trap-z-under|--trap-z-over]");
  if (argc == 3) {
    const std::string_view flag(argv[2]);
    if (flag == "--wrong-slice-stride") mode = Mode::WrongStride;
    else if (flag == "--trap-z-under") mode = Mode::TrapUnder;
    else if (flag == "--trap-z-over") mode = Mode::TrapOver;
    else require(false, "Unknown flag");
  }

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  {
    cudaMipmappedArray_t bad = nullptr;
    require(cudaMallocMipmappedArray(&bad, &channel, make_cudaExtent(4, 4, 4), 2,
                                     cudaArraySurfaceLoadStore | cudaArrayTextureGather) ==
                cudaErrorInvalidValue && bad == nullptr,
            "refused_3D_textureGather mismatch");
    require(cudaMallocMipmappedArray(&bad, &channel, make_cudaExtent(4, 0, 4), 2, kFlags) ==
                cudaErrorInvalidValue && bad == nullptr,
            "refused_3D_height0 mismatch");
  }

  cudaMipmappedArray_t mipmap = nullptr;
  require(cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(4, 4, 4), 2, kFlags) ==
              cudaSuccess && mipmap != nullptr,
          "cudaMallocMipmappedArray failed");
  {
    cudaArray_t bad_lv = nullptr;
    require(cudaGetMipmappedArrayLevel(&bad_lv, mipmap, 2) == cudaErrorInvalidValue,
            "refused_level_oob mismatch");
  }

  std::array<Level3D, 2> levels{{{4, 4, 4}, {2, 2, 2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    require(cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv)) ==
                cudaSuccess && levels[lv].handle != nullptr,
            "cudaGetMipmappedArrayLevel failed");
    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    require(cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle) == cudaSuccess,
            "cudaArrayGetInfo failed");
    require(actual_ext.width == levels[lv].width && actual_ext.height == levels[lv].height &&
                actual_ext.depth == levels[lv].depth && actual_ch.x == 32 && actual_ch.y == 0 &&
                actual_ch.z == 0 && actual_ch.w == 0 &&
                actual_ch.f == cudaChannelFormatKindUnsigned && actual_flags == kFlags,
            "Unexpected 3D mip level metadata");

    std::vector<uint32_t> init(levels[lv].total_words());
    for (size_t z = 0; z < levels[lv].depth; ++z) {
      for (size_t cell = 0; cell < levels[lv].slice_words(); ++cell) {
        init[z * levels[lv].slice_words() + cell] = sentinel(lv, z, cell);
      }
    }
    require(levels[lv].copy(init, cudaMemcpyHostToDevice) == cudaSuccess, "init H2D failed");
  }
  require(levels[0].handle != levels[1].handle, "3D mip levels share an array handle");

  if (mode == Mode::TrapUnder) {
    (void)staged_3d_read(levels[0], 0, 0, -1, cudaBoundaryModeTrap);
    return 0;
  }
  if (mode == Mode::TrapOver) {
    (void)staged_3d_read(levels[0], 0, 0, 4, cudaBoundaryModeTrap);
    return 0;
  }

  FILE* snap_f = std::fopen(argv[1], "wb");
  require(snap_f != nullptr, "Could not open snapshot output file");

  std::puts("surface_object_lifecycle=ABSENT_IN_EMULATOR");
  write_levels(levels, snap_f);

  const auto o_first = staged_3d_write(levels[0], 1, 2, 0, 0xdead0000u);
  const auto o_last = staged_3d_write(levels[0], 2, 1, mode == Mode::WrongStride ? 2 : 3, 0xbeef0003u);
  const auto o_l1 = staged_3d_write(levels[1], 1, 0, 1, 0x7fc00001u);

  const uint32_t b0 = staged_3d_read(levels[0], 1, 2, -1, cudaBoundaryModeZero);
  const uint32_t b1 = staged_3d_read(levels[0], 2, 1, 4, cudaBoundaryModeZero);
  const uint32_t b2 = staged_3d_read(levels[0], 4, 0, 0, cudaBoundaryModeZero);
  const uint32_t b3 = staged_3d_read(levels[0], 1, 2, -1, cudaBoundaryModeClamp);
  const uint32_t b4 = staged_3d_read(levels[0], 2, 1, 4, cudaBoundaryModeClamp);

  (void)staged_3d_write(levels[0], 0, 0, -1, 0xbad00001u, cudaBoundaryModeZero);
  (void)staged_3d_write(levels[0], 0, 0, 4, 0xbad00002u, cudaBoundaryModeZero);
  (void)staged_3d_write(levels[0], -1, -1, -1, 0xcafe0000u, cudaBoundaryModeClamp);
  (void)staged_3d_write(levels[0], 9, 9, 9, 0xcafe0003u, cudaBoundaryModeClamp);

  std::printf("writes first=(%08x->%08x) last=(%08x->%08x) l1=(%08x->%08x)\n",
              o_first[0], o_first[1], o_last[0], o_last[1], o_l1[0], o_l1[1]);
  std::printf("boundary_reads zero=(%08x,%08x,%08x) clamp=(%08x,%08x)\n", b0, b1, b2, b3, b4);

  write_levels(levels, snap_f);
  require(cudaFreeMipmappedArray(mipmap) == cudaSuccess, "cudaFreeMipmappedArray failed");
  std::fclose(snap_f);
  return 0;
}
