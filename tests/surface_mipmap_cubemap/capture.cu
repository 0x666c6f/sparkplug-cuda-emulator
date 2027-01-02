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

constexpr size_t kFaces = 6;
constexpr unsigned kFlags = cudaArrayCubemap | cudaArraySurfaceLoadStore;
constexpr size_t kTargetLevel = 0;
constexpr size_t kTargetFace = 3;
constexpr size_t kSwappedFace = 4;
constexpr int kWriteX = 2;
constexpr int kWriteY = 1;
constexpr uint32_t kWriteValue = 0xdeadbeefu;

struct CubemapLevel {
  size_t side;
  cudaArray_t handle = nullptr;

  size_t face_words() const { return side * side; }
  size_t total_words() const { return side * side * kFaces; }
};

__global__ void cubemap_surface_round_trip_kernel(cudaSurfaceObject_t surf_obj,
                                                  int byte_x,
                                                  int y,
                                                  int face,
                                                  uint32_t replacement,
                                                  uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surfCubemapread<unsigned>(surf_obj, byte_x, y, face);
  surfCubemapwrite(replacement, surf_obj, byte_x, y, face);
  unsigned post = 0;
  surfCubemapread(&post, surf_obj, byte_x, y, face);
  out_observed[1] = post;
}

uint32_t sentinel(size_t level, size_t face, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (face + 1) + cell);
}

std::vector<uint32_t> initial_level_words(size_t lv, const CubemapLevel& spec) {
  std::vector<uint32_t> words(spec.total_words());
  for (size_t face = 0; face < kFaces; ++face) {
    for (size_t cell = 0; cell < spec.face_words(); ++cell) {
      words[face * spec.face_words() + cell] = sentinel(lv, face, cell);
    }
  }
  return words;
}

cudaError_t copy_level(const CubemapLevel& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.side * sizeof(uint32_t), level.side, level.side);
  params.extent = make_cudaExtent(level.side, level.side, kFaces);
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

void dump_both_levels(const std::array<CubemapLevel, 2>& levels,
                      const char* tag,
                      FILE* status_f,
                      FILE* snap_bin_f,
                      FILE* snap_txt_f) {
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    std::vector<uint32_t> got(levels[lv].total_words(), 0);
    const cudaError_t err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_%s_D2H[level=%zu]", tag, lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
    if (std::fwrite(got.data(), sizeof(uint32_t), got.size(), snap_bin_f) != got.size()) {
      std::fprintf(stderr, "FATAL: fwrite snapshot failed\n");
      std::exit(2);
    }
    std::fprintf(snap_txt_f, "snapshot=%s level=%zu words=%zu:", tag, lv, got.size());
    for (uint32_t w : got) std::fprintf(snap_txt_f, " %08x", w);
    std::fprintf(snap_txt_f, "\n");
  }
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
  FILE* init_bin_f = std::fopen((out_dir / "gb10_initial.bin").c_str(), "wb");
  FILE* post_bin_f = std::fopen((out_dir / "gb10_after_write.bin").c_str(), "wb");
  FILE* ctrl_f = std::fopen((out_dir / "gb10_swapped_face.txt").c_str(), "w");
  if (!status_f || !snap_txt_f || !init_bin_f || !post_bin_f || !ctrl_f) {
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
      &mipmap, &channel, make_cudaExtent(4, 4, kFaces), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<CubemapLevel, 2> levels{{{4}, {2}}};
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

  // Snapshot 0: initial 120 words before targeted write
  dump_both_levels(levels, "initial", status_f, init_bin_f, snap_txt_f);

  // Targeted face-3 write on level 0 via public surface-object lifecycle
  {
    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = levels[kTargetLevel].handle;

    cudaSurfaceObject_t surf_obj = 0;
    err = cudaCreateSurfaceObject(&surf_obj, &res_desc);
    log_status(status_f, "cudaCreateSurfaceObject[level=0]", err,
               surf_obj != 0 ? "handle_non_zero=1" : "handle_non_zero=0");
    fail_if_err(err, "cudaCreateSurfaceObject");

    cudaResourceDesc queried{};
    std::memset(&queried, 0xA5, sizeof(queried));
    err = cudaGetSurfaceObjectResourceDesc(&queried, surf_obj);
    char extra[128];
    std::snprintf(extra, sizeof(extra), "resType=%d array_match=%d",
                  static_cast<int>(queried.resType),
                  queried.res.array.array == levels[kTargetLevel].handle ? 1 : 0);
    log_status(status_f, "cudaGetSurfaceObjectResourceDesc[level=0]", err, extra);
    fail_if_err(err, "cudaGetSurfaceObjectResourceDesc");

    const int byte_x = kWriteX * static_cast<int>(sizeof(uint32_t));
    cubemap_surface_round_trip_kernel<<<1, 32>>>(
        surf_obj, byte_x, kWriteY, static_cast<int>(kTargetFace), kWriteValue, d_observed);
    err = cudaGetLastError();
    log_status(status_f, "kernel_launch[level=0,face=3]", err);
    fail_if_err(err, "kernel_launch");

    err = cudaDeviceSynchronize();
    log_status(status_f, "cudaDeviceSynchronize[level=0,face=3]", err);
    fail_if_err(err, "cudaDeviceSynchronize");

    std::array<uint32_t, 2> observed{};
    err = cudaMemcpy(observed.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    log_status(status_f, "cudaMemcpy_observed_D2H", err);
    fail_if_err(err, "cudaMemcpy_observed_D2H");

    err = cudaDestroySurfaceObject(surf_obj);
    log_status(status_f, "cudaDestroySurfaceObject[level=0]", err);
    fail_if_err(err, "cudaDestroySurfaceObject");

    std::fprintf(snap_txt_f,
                 "target level=%zu face=%zu cell=(%d,%d) pre_read=%08x write=%08x post_read=%08x\n",
                 kTargetLevel, kTargetFace, kWriteX, kWriteY, observed[0], kWriteValue, observed[1]);
  }

  // Snapshot 1: post-write 120 words
  dump_both_levels(levels, "after_write", status_f, post_bin_f, snap_txt_f);

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // Swapped-face control (redirect face 3 write to face 4 on clean allocation)
  {
    cudaMipmappedArray_t cmip = nullptr;
    fail_if_err(cudaMallocMipmappedArray(&cmip, &channel, make_cudaExtent(4, 4, kFaces), 2, kFlags),
                "control cudaMallocMipmappedArray");
    std::array<CubemapLevel, 2> clevels{{{4}, {2}}};
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      fail_if_err(cudaGetMipmappedArrayLevel(&clevels[lv].handle, cmip, static_cast<unsigned>(lv)),
                  "control cudaGetMipmappedArrayLevel");
      auto init = initial_level_words(lv, clevels[lv]);
      fail_if_err(copy_level(clevels[lv], init, cudaMemcpyHostToDevice), "control init H2D");
    }
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = clevels[kTargetLevel].handle;
    cudaSurfaceObject_t csurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&csurf, &cdesc), "control cudaCreateSurfaceObject");
    const int byte_x = kWriteX * static_cast<int>(sizeof(uint32_t));
    cubemap_surface_round_trip_kernel<<<1, 32>>>(
        csurf, byte_x, kWriteY, static_cast<int>(kSwappedFace), kWriteValue, d_observed);
    fail_if_err(cudaGetLastError(), "control launch");
    fail_if_err(cudaDeviceSynchronize(), "control sync");
    std::array<uint32_t, 2> cobs{};
    fail_if_err(cudaMemcpy(cobs.data(), d_observed, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                "control obs");
    fail_if_err(cudaDestroySurfaceObject(csurf), "control destroy");
    std::fprintf(ctrl_f, "swapped_face_pre_read=%08x write=%08x post_read=%08x\n",
                 cobs[0], kWriteValue, cobs[1]);
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      std::vector<uint32_t> got(clevels[lv].total_words(), 0);
      fail_if_err(copy_level(clevels[lv], got, cudaMemcpyDeviceToHost), "control D2H");
      auto exp = initial_level_words(lv, clevels[lv]);
      if (lv == kTargetLevel) {
        exp[kTargetFace * clevels[lv].face_words() +
            static_cast<size_t>(kWriteY) * clevels[lv].side +
            static_cast<size_t>(kWriteX)] = kWriteValue;
      }
      for (size_t face = 0; face < kFaces; ++face) {
        for (size_t cell = 0; cell < clevels[lv].face_words(); ++cell) {
          const size_t idx = face * clevels[lv].face_words() + cell;
          if (got[idx] != exp[idx]) {
            std::fprintf(ctrl_f, "level %zu face %zu cell (%zu,%zu): expected %08x, got %08x\n",
                         lv, face, cell % clevels[lv].side, cell / clevels[lv].side,
                         exp[idx], got[idx]);
          }
        }
      }
    }
    fail_if_err(cudaFreeMipmappedArray(cmip), "control free");
  }

  fail_if_err(cudaFree(d_observed), "cudaFree(d_observed)");
  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(init_bin_f);
  std::fclose(post_bin_f);
  std::fclose(ctrl_f);
  std::puts("GB10 cubemap mipmap surface-object capture complete.");
  return 0;
}
