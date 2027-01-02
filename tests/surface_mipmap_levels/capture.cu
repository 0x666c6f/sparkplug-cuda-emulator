// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr int kWriteX = 1;
constexpr int kWriteY = 1;
constexpr unsigned kFlags = cudaArraySurfaceLoadStore;
constexpr std::array<uint32_t, 2> kWrites{0xdeadbeefu, 0x7fc01234u};

struct LevelSpec {
  size_t width;
  size_t height;
  cudaArray_t handle = nullptr;
};

__global__ void surface_round_trip_kernel(cudaSurfaceObject_t surf_obj,
                                          int byte_x,
                                          int y,
                                          uint32_t replacement,
                                          uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surf2Dread<unsigned>(surf_obj, byte_x, y);
  surf2Dwrite(replacement, surf_obj, byte_x, y);
  unsigned post = 0;
  surf2Dread(&post, surf_obj, byte_x, y);
  out_observed[1] = post;
}

cudaError_t copy_level(const LevelSpec& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.width * sizeof(uint32_t), level.width, level.height);
  params.extent = make_cudaExtent(level.width, level.height, 1);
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

std::vector<uint32_t> initial_level_words(size_t level_idx, size_t width, size_t height) {
  std::vector<uint32_t> words(width * height);
  for (size_t cell = 0; cell < words.size(); ++cell) {
    words[cell] = static_cast<uint32_t>(0x11000000u * (level_idx + 1) + cell);
  }
  return words;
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
  FILE* wrong_f = std::fopen((out_dir / "gb10_wrong_level.txt").c_str(), "w");
  if (!status_f || !snap_txt_f || !snap_bin_f || !wrong_f) {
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

  // --- Primary 2-level measurement ---
  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(
      &mipmap, &channel, make_cudaExtent(8, 6, 0), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<LevelSpec, 2> levels{{{8, 6}, {4, 3}}};
  for (size_t i = 0; i < levels.size(); ++i) {
    char op[64];
    char extra[256];
    err = cudaGetMipmappedArrayLevel(&levels[i].handle, mipmap, static_cast<unsigned>(i));
    std::snprintf(op, sizeof(op), "cudaGetMipmappedArrayLevel[level=%zu]", i);
    std::snprintf(extra, sizeof(extra), "handle_non_null=%d", levels[i].handle != nullptr ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaArray_t repeated = nullptr;
    err = cudaGetMipmappedArrayLevel(&repeated, mipmap, static_cast<unsigned>(i));
    std::snprintf(op, sizeof(op), "cudaGetMipmappedArrayLevel_repeat[level=%zu]", i);
    std::snprintf(extra, sizeof(extra), "same_handle=%d", repeated == levels[i].handle ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaChannelFormatDesc actual_ch{};
    cudaExtent actual_ext{};
    unsigned actual_flags = 0;
    err = cudaArrayGetInfo(&actual_ch, &actual_ext, &actual_flags, levels[i].handle);
    std::snprintf(op, sizeof(op), "cudaArrayGetInfo[level=%zu]", i);
    std::snprintf(extra, sizeof(extra),
                  "extent=%zux%zux%zu channel=(%d,%d,%d,%d,kind=%d) flags=0x%x",
                  actual_ext.width, actual_ext.height, actual_ext.depth,
                  actual_ch.x, actual_ch.y, actual_ch.z, actual_ch.w,
                  static_cast<int>(actual_ch.f), actual_flags);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    auto init = initial_level_words(i, levels[i].width, levels[i].height);
    err = copy_level(levels[i], init, cudaMemcpyHostToDevice);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_init_H2D[level=%zu]", i);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }
  std::fprintf(status_f, "distinct_level_handles=%d\n",
               levels[0].handle != levels[1].handle ? 1 : 0);

  for (size_t step = 0; step < levels.size(); ++step) {
    char op[96];
    char extra[256];

    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = levels[step].handle;

    cudaSurfaceObject_t surf_obj = 0;
    err = cudaCreateSurfaceObject(&surf_obj, &res_desc);
    std::snprintf(op, sizeof(op), "cudaCreateSurfaceObject[step=%zu,level=%zu]", step, step);
    std::snprintf(extra, sizeof(extra), "handle_non_zero=%d", surf_obj != 0 ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaResourceDesc queried{};
    std::memset(&queried, 0xA5, sizeof(queried));
    err = cudaGetSurfaceObjectResourceDesc(&queried, surf_obj);
    std::snprintf(op, sizeof(op), "cudaGetSurfaceObjectResourceDesc[step=%zu,level=%zu]", step, step);
    std::snprintf(extra, sizeof(extra), "resType=%d array_match=%d",
                  static_cast<int>(queried.resType),
                  queried.res.array.array == levels[step].handle ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    const int byte_x = kWriteX * static_cast<int>(sizeof(uint32_t));
    surface_round_trip_kernel<<<1, 32>>>(surf_obj, byte_x, kWriteY, kWrites[step], d_observed);
    err = cudaGetLastError();
    std::snprintf(op, sizeof(op), "kernel_launch[step=%zu,level=%zu]", step, step);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    err = cudaDeviceSynchronize();
    std::snprintf(op, sizeof(op), "cudaDeviceSynchronize[step=%zu,level=%zu]", step, step);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    std::array<uint32_t, 2> observed{};
    err = cudaMemcpy(observed.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy_observed_D2H[step=%zu,level=%zu]", step, step);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    err = cudaDestroySurfaceObject(surf_obj);
    std::snprintf(op, sizeof(op), "cudaDestroySurfaceObject[step=%zu,level=%zu]", step, step);
    log_status(status_f, op, err);
    fail_if_err(err, op);

    std::fprintf(snap_txt_f, "step=%zu target_level=%zu pre_read=%08x write=%08x post_read=%08x\n",
                 step, step, observed[0], kWrites[step], observed[1]);

    for (size_t lv = 0; lv < levels.size(); ++lv) {
      std::vector<uint32_t> got(levels[lv].width * levels[lv].height, 0);
      err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
      std::snprintf(op, sizeof(op), "cudaMemcpy3D_snap_D2H[step=%zu,level=%zu]", step, lv);
      log_status(status_f, op, err);
      fail_if_err(err, op);

      if (std::fwrite(got.data(), sizeof(uint32_t), got.size(), snap_bin_f) != got.size()) {
        std::fprintf(stderr, "FATAL: failed writing snapshot binary\n");
        return 2;
      }
      std::fprintf(snap_txt_f, "snapshot=%zu level=%zu words=%zu:", step, lv, got.size());
      for (uint32_t w : got) {
        std::fprintf(snap_txt_f, " %08x", w);
      }
      std::fprintf(snap_txt_f, "\n");
    }
  }

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // --- Wrong-level control on GB10 (redirect step 0 write to level 1) ---
  cudaMipmappedArray_t wrong_mip = nullptr;
  fail_if_err(cudaMallocMipmappedArray(&wrong_mip, &channel, make_cudaExtent(8, 6, 0), 2, kFlags),
              "wrong-level cudaMallocMipmappedArray");
  std::array<LevelSpec, 2> wlevels{{{8, 6}, {4, 3}}};
  for (size_t i = 0; i < wlevels.size(); ++i) {
    fail_if_err(cudaGetMipmappedArrayLevel(&wlevels[i].handle, wrong_mip, static_cast<unsigned>(i)),
                "wrong-level cudaGetMipmappedArrayLevel");
    auto init = initial_level_words(i, wlevels[i].width, wlevels[i].height);
    fail_if_err(copy_level(wlevels[i], init, cudaMemcpyHostToDevice), "wrong-level init H2D");
  }
  {
    cudaResourceDesc wdesc{};
    wdesc.resType = cudaResourceTypeArray;
    wdesc.res.array.array = wlevels[1].handle;  // Deliberately wrong level (1 instead of 0)
    cudaSurfaceObject_t wsurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&wsurf, &wdesc), "wrong-level cudaCreateSurfaceObject");
    const int byte_x = kWriteX * static_cast<int>(sizeof(uint32_t));
    surface_round_trip_kernel<<<1, 32>>>(wsurf, byte_x, kWriteY, kWrites[0], d_observed);
    fail_if_err(cudaGetLastError(), "wrong-level launch");
    fail_if_err(cudaDeviceSynchronize(), "wrong-level sync");
    std::array<uint32_t, 2> wobs{};
    fail_if_err(cudaMemcpy(wobs.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "wrong-level obs");
    fail_if_err(cudaDestroySurfaceObject(wsurf), "wrong-level destroy");
    std::fprintf(wrong_f, "wrong_level_pre_read=%08x write=%08x post_read=%08x\n",
                 wobs[0], kWrites[0], wobs[1]);
    for (size_t lv = 0; lv < wlevels.size(); ++lv) {
      std::vector<uint32_t> got(wlevels[lv].width * wlevels[lv].height, 0);
      fail_if_err(copy_level(wlevels[lv], got, cudaMemcpyDeviceToHost), "wrong-level D2H");
      auto exp = initial_level_words(lv, wlevels[lv].width, wlevels[lv].height);
      if (lv == 0) exp[kWriteY * wlevels[lv].width + kWriteX] = kWrites[0];
      for (size_t cell = 0; cell < got.size(); ++cell) {
        if (got[cell] != exp[cell]) {
          std::fprintf(wrong_f, "level %zu cell (%zu,%zu): expected %08x, got %08x\n",
                       lv, cell % wlevels[lv].width, cell / wlevels[lv].width,
                       exp[cell], got[cell]);
        }
      }
    }
  }
  fail_if_err(cudaFreeMipmappedArray(wrong_mip), "wrong-level free");
  fail_if_err(cudaFree(d_observed), "cudaFree(d_observed)");

  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(snap_bin_f);
  std::fclose(wrong_f);
  std::puts("GB10 mipmap surface-object capture complete.");
  return 0;
}
