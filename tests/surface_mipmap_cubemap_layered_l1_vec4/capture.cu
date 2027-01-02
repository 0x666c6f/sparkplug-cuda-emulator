// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

constexpr size_t kCubes = 2;
constexpr size_t kFaces = 6;
constexpr size_t kLayerFaces = kCubes * kFaces;  // 12
constexpr unsigned kFlags = cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore;

constexpr size_t kTargetLevel = 1;
constexpr size_t kTargetCube = 1;
constexpr size_t kTargetFace = 4;  // layerface = 10; adjacent guards = 9 and 11
constexpr int kWriteX = 1;
constexpr int kWriteY = 0;
constexpr uint4 kWriteValue{0xdead0000u, 0xbeef0001u, 0xcafe0002u, 0x7fc00003u};

struct LevelVec4 {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_texels() const { return side * side; }
  size_t total_texels() const { return side * side * kLayerFaces; }
};

__global__ void surf_cubemap_layered_vec4_kernel(cudaSurfaceObject_t surf_obj,
                                                 int byte_x,
                                                 int y,
                                                 int layerface,
                                                 uint4 replacement,
                                                 uint4* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surfCubemapLayeredread<uint4>(surf_obj, byte_x, y, layerface);
  surfCubemapLayeredwrite(replacement, surf_obj, byte_x, y, layerface);
  uint4 post{};
  surfCubemapLayeredread(&post, surf_obj, byte_x, y, layerface);
  out_observed[1] = post;
}

uint4 sentinel(size_t level, size_t cube, size_t face, size_t cell) {
  const uint32_t base = static_cast<uint32_t>(
      (0x10000000u * (level + 1)) | (0x01000000u * (cube + 1)) |
      (0x00100000u * (face + 1)) | (cell << 8));
  return uint4{base | 0u, base | 1u, base | 2u, base | 3u};
}

bool eq4(const uint4& a, const uint4& b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

std::vector<uint4> initial_level_texels(size_t lv, const LevelVec4& spec) {
  std::vector<uint4> out(spec.total_texels());
  for (size_t cube = 0; cube < kCubes; ++cube) {
    for (size_t face = 0; face < kFaces; ++face) {
      const size_t lf = cube * kFaces + face;
      for (size_t cell = 0; cell < spec.face_texels(); ++cell) {
        out[lf * spec.face_texels() + cell] = sentinel(lv, cube, face, cell);
      }
    }
  }
  return out;
}

cudaError_t copy_level(const LevelVec4& level,
                       std::vector<uint4>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.side * sizeof(uint4), level.side, level.side);
  params.extent = make_cudaExtent(level.side, level.side, kLayerFaces);
  params.kind = direction;
  if (direction == cudaMemcpyHostToDevice) {
    params.srcPtr = host_ptr;
    params.dstArray = level.handle;
  } else {
    params.srcArray = level.handle;
    params.dstPtr = host_ptr;
  }
  return cudaMemcpy3D(&params);
}

void log_status(FILE* f, const char* op, cudaError_t err, const char* extra = nullptr) {
  if (extra && extra[0] != '\0') {
    std::fprintf(f, "%s status=%d (%s) %s\n", op, static_cast<int>(err),
                 cudaGetErrorName(err), extra);
  } else {
    std::fprintf(f, "%s status=%d (%s)\n", op, static_cast<int>(err),
                 cudaGetErrorName(err));
  }
}

void fail_if_err(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "FATAL: %s failed: %d (%s): %s\n", what,
                 static_cast<int>(err), cudaGetErrorName(err),
                 cudaGetErrorString(err));
    std::exit(2);
  }
}

void dump_both_levels(const std::array<LevelVec4, 2>& levels,
                      const char* tag,
                      FILE* status_f,
                      const std::filesystem::path& bin_path) {
  FILE* bin_f = std::fopen(bin_path.c_str(), "wb");
  if (!bin_f) {
    std::fprintf(stderr, "FATAL: could not open %s\n", bin_path.c_str());
    std::exit(2);
  }
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    std::vector<uint4> got(levels[lv].total_texels());
    const cudaError_t err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_%s_D2H[level=%zu]", tag, lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
    if (std::fwrite(got.data(), sizeof(uint4), got.size(), bin_f) != got.size()) {
      std::fprintf(stderr, "FATAL: fwrite failed\n");
      std::exit(2);
    }
  }
  std::fclose(bin_f);
}

void run_control(const char* label,
                 size_t actual_level,
                 int actual_lf,
                 const cudaChannelFormatDesc& channel,
                 uint4* d_obs,
                 FILE* ctrl_f) {
  cudaMipmappedArray_t mip = nullptr;
  fail_if_err(cudaMallocMipmappedArray(&mip, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags),
              "control alloc");
  std::array<LevelVec4, 2> levels{{{4}, {2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    fail_if_err(cudaGetMipmappedArrayLevel(&levels[lv].handle, mip, static_cast<unsigned>(lv)),
                "control level");
    auto init = initial_level_texels(lv, levels[lv]);
    fail_if_err(copy_level(levels[lv], init, cudaMemcpyHostToDevice), "control init");
  }
  cudaResourceDesc desc{};
  desc.resType = cudaResourceTypeArray;
  desc.res.array.array = levels[actual_level].handle;
  cudaSurfaceObject_t surf = 0;
  fail_if_err(cudaCreateSurfaceObject(&surf, &desc), "control surf");
  surf_cubemap_layered_vec4_kernel<<<1, 32>>>(
      surf, kWriteX * static_cast<int>(sizeof(uint4)), kWriteY, actual_lf, kWriteValue, d_obs);
  fail_if_err(cudaGetLastError(), "control launch");
  fail_if_err(cudaDeviceSynchronize(), "control sync");
  fail_if_err(cudaDestroySurfaceObject(surf), "control destroy");

  for (size_t lv = 0; lv < levels.size(); ++lv) {
    std::vector<uint4> got(levels[lv].total_texels());
    fail_if_err(copy_level(levels[lv], got, cudaMemcpyDeviceToHost), "control D2H");
    auto exp = initial_level_texels(lv, levels[lv]);
    if (lv == kTargetLevel) {
      const size_t tlf = kTargetCube * kFaces + kTargetFace;
      exp[tlf * levels[lv].face_texels() + static_cast<size_t>(kWriteY) * levels[lv].side + kWriteX] =
          kWriteValue;
    }
    for (size_t cube = 0; cube < kCubes; ++cube) {
      for (size_t face = 0; face < kFaces; ++face) {
        const size_t lf = cube * kFaces + face;
        for (size_t cell = 0; cell < levels[lv].face_texels(); ++cell) {
          const size_t idx = lf * levels[lv].face_texels() + cell;
          if (!eq4(got[idx], exp[idx])) {
            const auto& e = exp[idx];
            const auto& g = got[idx];
            std::fprintf(ctrl_f,
                         "[%s] level %zu lf %zu (cube %zu face %zu) cell (%zu,%zu): "
                         "expected (%08x,%08x,%08x,%08x), got (%08x,%08x,%08x,%08x)\n",
                         label, lv, lf, cube, face, cell % levels[lv].side, cell / levels[lv].side,
                         e.x, e.y, e.z, e.w, g.x, g.y, g.z, g.w);
          }
        }
      }
    }
  }
  fail_if_err(cudaFreeMipmappedArray(mip), "control free");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <out_dir>\n", argv[0]);
    return 2;
  }
  const std::filesystem::path out_dir(argv[1]);
  std::filesystem::create_directories(out_dir);

  FILE* status_f = std::fopen((out_dir / "gb10_api_statuses.txt").c_str(), "w");
  FILE* obs_f = std::fopen((out_dir / "gb10_observed.txt").c_str(), "w");
  FILE* ctrl_f = std::fopen((out_dir / "gb10_controls.txt").c_str(), "w");
  if (!status_f || !obs_f || !ctrl_f) {
    std::fprintf(stderr, "FATAL: could not open output files\n");
    return 2;
  }

  int device = 0;
  cudaDeviceProp prop{};
  fail_if_err(cudaGetDevice(&device), "cudaGetDevice");
  fail_if_err(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  std::fprintf(status_f, "# device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

  uint4* d_obs = nullptr;
  fail_if_err(cudaMalloc(&d_obs, 2 * sizeof(uint4)), "cudaMalloc");

  const auto channel = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(
      &mipmap, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<LevelVec4, 2> levels{{{4}, {2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    char extra[256];
    err = cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv));
    std::snprintf(op, sizeof(op), "cudaGetMipmappedArrayLevel[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra), "handle_non_null=%d", levels[lv].handle != nullptr ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    err = cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[lv].handle);
    std::snprintf(op, sizeof(op), "cudaArrayGetInfo[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra),
                  "extent=%zux%zux%zu channel=(%d,%d,%d,%d,kind=%d) flags=0x%x",
                  actual_ext.width, actual_ext.height, actual_ext.depth,
                  actual_ch.x, actual_ch.y, actual_ch.z, actual_ch.w,
                  static_cast<int>(actual_ch.f), actual_flags);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    auto init = initial_level_texels(lv, levels[lv]);
    err = copy_level(levels[lv], init, cudaMemcpyHostToDevice);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_init_H2D[level=%zu]", lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }
  std::fprintf(status_f, "distinct_level_handles=%d\n",
               levels[0].handle != levels[1].handle ? 1 : 0);

  dump_both_levels(levels, "initial", status_f, out_dir / "gb10_initial.bin");

  // Bind Level 1 via public cudaCreateSurfaceObject
  {
    cudaResourceDesc desc{};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = levels[kTargetLevel].handle;
    cudaSurfaceObject_t surf = 0;
    err = cudaCreateSurfaceObject(&surf, &desc);
    log_status(status_f, "cudaCreateSurfaceObject[level=1]", err,
               surf != 0 ? "handle_non_zero=1" : "handle_non_zero=0");
    fail_if_err(err, "cudaCreateSurfaceObject");

    cudaResourceDesc queried{};
    std::memset(&queried, 0xA5, sizeof(queried));
    err = cudaGetSurfaceObjectResourceDesc(&queried, surf);
    char extra[128];
    std::snprintf(extra, sizeof(extra), "resType=%d array_match=%d",
                  static_cast<int>(queried.resType),
                  queried.res.array.array == levels[kTargetLevel].handle ? 1 : 0);
    log_status(status_f, "cudaGetSurfaceObjectResourceDesc[level=1]", err, extra);
    fail_if_err(err, "cudaGetSurfaceObjectResourceDesc");

    const int lf = static_cast<int>(kTargetCube * kFaces + kTargetFace);
    surf_cubemap_layered_vec4_kernel<<<1, 32>>>(
        surf, kWriteX * static_cast<int>(sizeof(uint4)), kWriteY, lf, kWriteValue, d_obs);
    err = cudaGetLastError();
    log_status(status_f, "kernel_launch[level=1,lf=10]", err);
    fail_if_err(err, "kernel_launch");

    err = cudaDeviceSynchronize();
    log_status(status_f, "cudaDeviceSynchronize[level=1,lf=10]", err);
    fail_if_err(err, "cudaDeviceSynchronize");

    std::array<uint4, 2> obs{};
    err = cudaMemcpy(obs.data(), d_obs, 2 * sizeof(uint4), cudaMemcpyDeviceToHost);
    log_status(status_f, "cudaMemcpy_observed_D2H", err);
    fail_if_err(err, "cudaMemcpy_observed_D2H");

    err = cudaDestroySurfaceObject(surf);
    log_status(status_f, "cudaDestroySurfaceObject[level=1]", err);
    fail_if_err(err, "cudaDestroySurfaceObject");

    std::fprintf(obs_f,
                 "target level=1 lf=10 (cube=1,face=4) cell=(1,0) "
                 "pre=(%08x,%08x,%08x,%08x) post=(%08x,%08x,%08x,%08x)\n",
                 obs[0].x, obs[0].y, obs[0].z, obs[0].w,
                 obs[1].x, obs[1].y, obs[1].z, obs[1].w);
  }

  dump_both_levels(levels, "after_write", status_f, out_dir / "gb10_after_write.bin");

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // Both wrong-layer (lf=9 instead of lf=10) and wrong-level (level=0 instead of level=1) controls
  run_control("wrong-layer", kTargetLevel, 9, channel, d_obs, ctrl_f);
  run_control("wrong-level", 0, 10, channel, d_obs, ctrl_f);

  fail_if_err(cudaFree(d_obs), "cudaFree");
  std::fclose(status_f);
  std::fclose(obs_f);
  std::fclose(ctrl_f);
  std::puts("GB10 Level-1 uint4 layered cubemap capture complete.");
  return 0;
}
