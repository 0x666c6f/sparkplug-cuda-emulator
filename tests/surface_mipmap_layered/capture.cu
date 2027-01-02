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

struct LevelSpec {
  size_t width;
  size_t height;
  size_t layers;
  cudaArray_t handle = nullptr;

  size_t layer_words() const { return width * height; }
  size_t total_words() const { return width * height * layers; }
};

__global__ void layered_surface_round_trip_kernel(cudaSurfaceObject_t surf_obj,
                                                  int byte_x,
                                                  int y,
                                                  int layer,
                                                  uint32_t replacement,
                                                  uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surf2DLayeredread<unsigned>(surf_obj, byte_x, y, layer);
  surf2DLayeredwrite(replacement, surf_obj, byte_x, y, layer);
  unsigned post = 0;
  surf2DLayeredread(&post, surf_obj, byte_x, y, layer);
  out_observed[1] = post;
}

uint32_t sentinel(size_t level, size_t layer, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x00100000u * (layer + 1) + cell);
}

std::vector<uint32_t> initial_level_words(size_t lv, const LevelSpec& spec) {
  std::vector<uint32_t> words(spec.total_words());
  for (size_t layer = 0; layer < spec.layers; ++layer) {
    for (size_t cell = 0; cell < spec.layer_words(); ++cell) {
      words[layer * spec.layer_words() + cell] = sentinel(lv, layer, cell);
    }
  }
  return words;
}

cudaError_t copy_level(const LevelSpec& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.width * sizeof(uint32_t), level.width, level.height);
  params.extent = make_cudaExtent(level.width, level.height, level.layers);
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

void run_wrong_control(const char* label,
                       size_t actual_level,
                       size_t actual_layer,
                       const cudaChannelFormatDesc& channel,
                       uint32_t* d_observed,
                       FILE* ctrl_f) {
  cudaMipmappedArray_t mip = nullptr;
  fail_if_err(cudaMallocMipmappedArray(&mip, &channel, make_cudaExtent(8, 6, kLayers), 2, kFlags),
              "control cudaMallocMipmappedArray");
  std::array<LevelSpec, 2> levels{{{8, 6, kLayers}, {4, 3, kLayers}}};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    fail_if_err(cudaGetMipmappedArrayLevel(&levels[lv].handle, mip, static_cast<unsigned>(lv)),
                "control cudaGetMipmappedArrayLevel");
    auto init = initial_level_words(lv, levels[lv]);
    fail_if_err(copy_level(levels[lv], init, cudaMemcpyHostToDevice), "control init H2D");
  }
  const auto& step0 = kSteps[0];
  cudaResourceDesc desc{};
  desc.resType = cudaResourceTypeArray;
  desc.res.array.array = levels[actual_level].handle;
  cudaSurfaceObject_t surf = 0;
  fail_if_err(cudaCreateSurfaceObject(&surf, &desc), "control cudaCreateSurfaceObject");
  const int byte_x = step0.x * static_cast<int>(sizeof(uint32_t));
  layered_surface_round_trip_kernel<<<1, 32>>>(
      surf, byte_x, step0.y, static_cast<int>(actual_layer), step0.value, d_observed);
  fail_if_err(cudaGetLastError(), "control launch");
  fail_if_err(cudaDeviceSynchronize(), "control sync");
  std::array<uint32_t, 2> obs{};
  fail_if_err(cudaMemcpy(obs.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost),
              "control obs");
  fail_if_err(cudaDestroySurfaceObject(surf), "control destroy");

  std::fprintf(ctrl_f, "[%s] pre_read=%08x write=%08x post_read=%08x\n",
               label, obs[0], step0.value, obs[1]);
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    std::vector<uint32_t> got(levels[lv].total_words(), 0);
    fail_if_err(copy_level(levels[lv], got, cudaMemcpyDeviceToHost), "control D2H");
    auto exp = initial_level_words(lv, levels[lv]);
    if (lv == step0.level) {
      exp[step0.layer * levels[lv].layer_words() +
          static_cast<size_t>(step0.y) * levels[lv].width +
          static_cast<size_t>(step0.x)] = step0.value;
    }
    for (size_t layer = 0; layer < levels[lv].layers; ++layer) {
      for (size_t cell = 0; cell < levels[lv].layer_words(); ++cell) {
        const size_t idx = layer * levels[lv].layer_words() + cell;
        if (got[idx] != exp[idx]) {
          std::fprintf(ctrl_f, "[%s] level %zu layer %zu cell (%zu,%zu): expected %08x, got %08x\n",
                       label, lv, layer, cell % levels[lv].width, cell / levels[lv].width,
                       exp[idx], got[idx]);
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
  FILE* snap_txt_f = std::fopen((out_dir / "gb10_snapshots.txt").c_str(), "w");
  FILE* snap_bin_f = std::fopen((out_dir / "gb10_snapshots.bin").c_str(), "wb");
  FILE* ctrl_f = std::fopen((out_dir / "gb10_controls.txt").c_str(), "w");
  if (!status_f || !snap_txt_f || !snap_bin_f || !ctrl_f) {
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
      &mipmap, &channel, make_cudaExtent(8, 6, kLayers), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<LevelSpec, 2> levels{{{8, 6, kLayers}, {4, 3, kLayers}}};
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

  for (size_t s = 0; s < kSteps.size(); ++s) {
    const auto& step = kSteps[s];
    char op[96];
    char extra[256];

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
    layered_surface_round_trip_kernel<<<1, 32>>>(
        surf_obj, byte_x, step.y, static_cast<int>(step.layer), step.value, d_observed);
    err = cudaGetLastError();
    std::snprintf(op, sizeof(op), "kernel_launch[step=%zu,level=%zu,layer=%zu]", s, step.level, step.layer);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    err = cudaDeviceSynchronize();
    std::snprintf(op, sizeof(op), "cudaDeviceSynchronize[step=%zu,level=%zu,layer=%zu]", s, step.level, step.layer);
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
                 "step=%zu level=%zu layer=%zu cell=(%d,%d) pre_read=%08x write=%08x post_read=%08x\n",
                 s, step.level, step.layer, step.x, step.y, observed[0], step.value, observed[1]);

    for (size_t lv = 0; lv < levels.size(); ++lv) {
      std::vector<uint32_t> got(levels[lv].total_words(), 0);
      err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
      std::snprintf(op, sizeof(op), "cudaMemcpy3D_snap_D2H[step=%zu,level=%zu]", s, lv);
      log_status(status_f, op, err);
      fail_if_err(err, op);

      if (std::fwrite(got.data(), sizeof(uint32_t), got.size(), snap_bin_f) != got.size()) {
        std::fprintf(stderr, "FATAL: failed writing snapshot binary\n");
        return 2;
      }
      std::fprintf(snap_txt_f, "snapshot=%zu level=%zu words=%zu:", s, lv, got.size());
      for (uint32_t w : got) std::fprintf(snap_txt_f, " %08x", w);
      std::fprintf(snap_txt_f, "\n");
    }
  }

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  run_wrong_control("wrong-layer", 0, 2, channel, d_observed, ctrl_f);
  run_wrong_control("wrong-level", 1, 1, channel, d_observed, ctrl_f);

  fail_if_err(cudaFree(d_observed), "cudaFree(d_observed)");
  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(snap_bin_f);
  std::fclose(ctrl_f);
  std::puts("GB10 layered mipmap surface-object capture complete.");
  return 0;
}
