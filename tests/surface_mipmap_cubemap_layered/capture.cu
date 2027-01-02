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

struct LayeredCubemapLevel {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_words() const { return side * side; }
  size_t total_words() const { return side * side * kLayerFaces; }
};

__global__ void cubemap_layered_round_trip_kernel(cudaSurfaceObject_t surf_obj,
                                                  int byte_x,
                                                  int y,
                                                  int layerface,
                                                  uint32_t replacement,
                                                  uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surfCubemapLayeredread<unsigned>(surf_obj, byte_x, y, layerface);
  surfCubemapLayeredwrite(replacement, surf_obj, byte_x, y, layerface);
  unsigned post = 0;
  surfCubemapLayeredread(&post, surf_obj, byte_x, y, layerface);
  out_observed[1] = post;
}

uint32_t sentinel(size_t level, size_t cube, size_t face, size_t cell) {
  return static_cast<uint32_t>(
      0x10000000u * (level + 1) + 0x01000000u * (cube + 1) + 0x00100000u * (face + 1) + cell);
}

std::vector<uint32_t> initial_level_words(size_t lv, const LayeredCubemapLevel& spec) {
  std::vector<uint32_t> words(spec.total_words());
  for (size_t cube = 0; cube < kCubes; ++cube) {
    for (size_t face = 0; face < kFaces; ++face) {
      const size_t lf = cube * kFaces + face;
      for (size_t cell = 0; cell < spec.face_words(); ++cell) {
        words[lf * spec.face_words() + cell] = sentinel(lv, cube, face, cell);
      }
    }
  }
  return words;
}

cudaError_t copy_level(const LayeredCubemapLevel& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.side * sizeof(uint32_t), level.side, level.side);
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

void dump_both_levels(const std::array<LayeredCubemapLevel, 2>& levels,
                      const char* tag,
                      FILE* status_f,
                      const std::filesystem::path& bin_path,
                      FILE* snap_txt_f) {
  FILE* bin_f = std::fopen(bin_path.c_str(), "wb");
  if (!bin_f) {
    std::fprintf(stderr, "FATAL: could not open %s\n", bin_path.c_str());
    std::exit(2);
  }
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    std::vector<uint32_t> got(levels[lv].total_words(), 0);
    const cudaError_t err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_%s_D2H[level=%zu]", tag, lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
    if (std::fwrite(got.data(), sizeof(uint32_t), got.size(), bin_f) != got.size()) {
      std::fprintf(stderr, "FATAL: fwrite failed\n");
      std::exit(2);
    }
    std::fprintf(snap_txt_f, "snapshot=%s level=%zu words=%zu:", tag, lv, got.size());
    for (uint32_t w : got) std::fprintf(snap_txt_f, " %08x", w);
    std::fprintf(snap_txt_f, "\n");
  }
  std::fclose(bin_f);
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
  FILE* snap_txt_f = std::fopen((out_dir / "gb10_snapshots.txt").c_str(), "w");
  FILE* ctrl_f = std::fopen((out_dir / "gb10_wrong_stride.txt").c_str(), "w");
  if (!status_f || !snap_txt_f || !ctrl_f) {
    std::fprintf(stderr, "FATAL: could not open output files in %s\n", argv[1]);
    return 2;
  }

  int device = 0;
  cudaDeviceProp prop{};
  fail_if_err(cudaGetDevice(&device), "cudaGetDevice");
  fail_if_err(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  std::fprintf(status_f, "# device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

  uint32_t* d_observed = nullptr;
  fail_if_err(cudaMalloc(&d_observed, 2 * sizeof(uint32_t)), "cudaMalloc(d_observed)");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(
      &mipmap, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<LayeredCubemapLevel, 2> levels{{{4}, {2}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    char extra[256];
    err = cudaGetMipmappedArrayLevel(&levels[lv].handle, mipmap, static_cast<unsigned>(lv));
    std::snprintf(op, sizeof(op), "cudaGetMipmappedArrayLevel[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra), "handle_non_null=%d", levels[lv].handle != nullptr ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaArray_t repeated = nullptr;
    err = cudaGetMipmappedArrayLevel(&repeated, mipmap, static_cast<unsigned>(lv));
    std::snprintf(op, sizeof(op), "cudaGetMipmappedArrayLevel_repeat[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra), "same_handle=%d", repeated == levels[lv].handle ? 1 : 0);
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

    auto init = initial_level_words(lv, levels[lv]);
    err = copy_level(levels[lv], init, cudaMemcpyHostToDevice);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_init_H2D[level=%zu]", lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }
  std::fprintf(status_f, "distinct_level_handles=%d\n",
               levels[0].handle != levels[1].handle ? 1 : 0);

  dump_both_levels(levels, "initial", status_f, out_dir / "gb10_initial.bin", snap_txt_f);

  for (size_t s = 0; s < kSteps.size(); ++s) {
    const auto& step = kSteps[s];
    char op[96];
    char extra[256];
    const int layerface = static_cast<int>(step.cube * kFaces + step.face);

    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = levels[step.level].handle;

    cudaSurfaceObject_t surf_obj = 0;
    err = cudaCreateSurfaceObject(&surf_obj, &res_desc);
    std::snprintf(op, sizeof(op), "cudaCreateSurfaceObject[step=%zu,level=%zu]", s, step.level);
    std::snprintf(extra, sizeof(extra), "handle_non_zero=%d", surf_obj != 0 ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaResourceDesc queried{};
    std::memset(&queried, 0xA5, sizeof(queried));
    err = cudaGetSurfaceObjectResourceDesc(&queried, surf_obj);
    std::snprintf(op, sizeof(op), "cudaGetSurfaceObjectResourceDesc[step=%zu,level=%zu]", s, step.level);
    std::snprintf(extra, sizeof(extra), "resType=%d array_match=%d",
                  static_cast<int>(queried.resType),
                  queried.res.array.array == levels[step.level].handle ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    const int byte_x = step.x * static_cast<int>(sizeof(uint32_t));
    cubemap_layered_round_trip_kernel<<<1, 32>>>(
        surf_obj, byte_x, step.y, layerface, step.value, d_observed);
    err = cudaGetLastError();
    std::snprintf(op, sizeof(op), "kernel_launch[step=%zu,cube=%zu,face=%zu]", s, step.cube, step.face);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    err = cudaDeviceSynchronize();
    std::snprintf(op, sizeof(op), "cudaDeviceSynchronize[step=%zu]", s);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    std::array<uint32_t, 2> observed{};
    err = cudaMemcpy(observed.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy_observed_D2H[step=%zu]", s);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    err = cudaDestroySurfaceObject(surf_obj);
    std::snprintf(op, sizeof(op), "cudaDestroySurfaceObject[step=%zu,level=%zu]", s, step.level);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    std::fprintf(snap_txt_f,
                 "step=%zu level=%zu cube=%zu face=%zu layerface=%d cell=(%d,%d) pre_read=%08x write=%08x post_read=%08x\n",
                 s, step.level, step.cube, step.face, layerface, step.x, step.y,
                 observed[0], step.value, observed[1]);

    const char* tag = (s == 0) ? "after_cube0" : "after_cube1";
    const auto path = out_dir / (s == 0 ? "gb10_after_cube0.bin" : "gb10_after_cube1.bin");
    dump_both_levels(levels, tag, status_f, path, snap_txt_f);
  }

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // Wrong-stride / cube-alias control on GB10: alias cube 1 onto cube 0 (layerface=2 instead of 8)
  {
    cudaMipmappedArray_t cmip = nullptr;
    fail_if_err(cudaMallocMipmappedArray(&cmip, &channel, make_cudaExtent(4, 4, kLayerFaces), 2, kFlags),
                "control cudaMallocMipmappedArray");
    std::array<LayeredCubemapLevel, 2> clevels{{{4}, {2}}};
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      fail_if_err(cudaGetMipmappedArrayLevel(&clevels[lv].handle, cmip, static_cast<unsigned>(lv)),
                  "control cudaGetMipmappedArrayLevel");
      auto init = initial_level_words(lv, clevels[lv]);
      fail_if_err(copy_level(clevels[lv], init, cudaMemcpyHostToDevice), "control init H2D");
    }
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = clevels[0].handle;
    cudaSurfaceObject_t csurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&csurf, &cdesc), "control cudaCreateSurfaceObject");
    for (size_t s = 0; s < kSteps.size(); ++s) {
      const auto& step = kSteps[s];
      const size_t actual_cube = (s == 1) ? 0 : step.cube;  // Wrong cube stride (aliases cube 1 -> cube 0)
      const int lf = static_cast<int>(actual_cube * kFaces + step.face);
      const int byte_x = step.x * static_cast<int>(sizeof(uint32_t));
      cubemap_layered_round_trip_kernel<<<1, 32>>>(csurf, byte_x, step.y, lf, step.value, d_observed);
      fail_if_err(cudaGetLastError(), "control launch");
      fail_if_err(cudaDeviceSynchronize(), "control sync");
      std::array<uint32_t, 2> cobs{};
      fail_if_err(cudaMemcpy(cobs.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                  "control obs");
      if (s == 1) {
        std::fprintf(ctrl_f, "wrong_stride_step1_pre_read=%08x write=%08x post_read=%08x\n",
                     cobs[0], step.value, cobs[1]);
      }
    }
    fail_if_err(cudaDestroySurfaceObject(csurf), "control destroy");
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      std::vector<uint32_t> got(clevels[lv].total_words(), 0);
      fail_if_err(copy_level(clevels[lv], got, cudaMemcpyDeviceToHost), "control D2H");
      auto exp = initial_level_words(lv, clevels[lv]);
      if (lv == 0) {
        for (const auto& step : kSteps) {
          const size_t lf = step.cube * kFaces + step.face;
          exp[lf * clevels[lv].face_words() +
              static_cast<size_t>(step.y) * clevels[lv].side +
              static_cast<size_t>(step.x)] = step.value;
        }
      }
      for (size_t cube = 0; cube < kCubes; ++cube) {
        for (size_t face = 0; face < kFaces; ++face) {
          const size_t lf = cube * kFaces + face;
          for (size_t cell = 0; cell < clevels[lv].face_words(); ++cell) {
            const size_t idx = lf * clevels[lv].face_words() + cell;
            if (got[idx] != exp[idx]) {
              std::fprintf(ctrl_f, "level %zu cube %zu face %zu cell (%zu,%zu): expected %08x, got %08x\n",
                           lv, cube, face, cell % clevels[lv].side, cell / clevels[lv].side,
                           exp[idx], got[idx]);
            }
          }
        }
      }
    }
    fail_if_err(cudaFreeMipmappedArray(cmip), "control free");
  }

  fail_if_err(cudaFree(d_observed), "cudaFree(d_observed)");
  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(ctrl_f);
  std::puts("GB10 layered cubemap mipmap surface-object capture complete.");
  return 0;
}
