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

constexpr unsigned kFlags = cudaArraySurfaceLoadStore;
constexpr size_t kTargetLevel = 1;
constexpr size_t kWrongLevel = 2;
constexpr int kWriteX = 3;
constexpr uint2 kWriteValue{0xdead0001u, 0xbeef0002u};

struct Level1D {
  size_t width;
  cudaArray_t handle = nullptr;
};

__global__ void surf1d_write_and_boundary_kernel(cudaSurfaceObject_t surf_obj,
                                                 int byte_x,
                                                 uint2 replacement,
                                                 int run_boundaries,
                                                 uint2* out_buf) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_buf[0] = surf1Dread<uint2>(surf_obj, byte_x, cudaBoundaryModeTrap);
  surf1Dwrite(replacement, surf_obj, byte_x, cudaBoundaryModeTrap);
  uint2 post{};
  surf1Dread(&post, surf_obj, byte_x, cudaBoundaryModeTrap);
  out_buf[1] = post;
  if (run_boundaries) {
    out_buf[2] = surf1Dread<uint2>(surf_obj, -1 * 8, cudaBoundaryModeZero);
    out_buf[3] = surf1Dread<uint2>(surf_obj, 8 * 8, cudaBoundaryModeZero);
    surf1Dwrite(uint2{0xbad00001u, 0xbad00002u}, surf_obj, -1 * 8, cudaBoundaryModeZero);
    surf1Dwrite(uint2{0xbad00003u, 0xbad00004u}, surf_obj, 8 * 8, cudaBoundaryModeZero);
    out_buf[4] = surf1Dread<uint2>(surf_obj, -1 * 8, cudaBoundaryModeClamp);
    out_buf[5] = surf1Dread<uint2>(surf_obj, 8 * 8, cudaBoundaryModeClamp);
  }
}

uint2 sentinel(size_t level, size_t x) {
  const uint32_t base = static_cast<uint32_t>((0x10000000u * (level + 1)) | (x << 4));
  return uint2{base | 0u, base | 1u};
}

bool eq2(const uint2& a, const uint2& b) {
  return a.x == b.x && a.y == b.y;
}

std::vector<uint2> initial_level_texels(size_t lv, size_t width) {
  std::vector<uint2> out(width);
  for (size_t x = 0; x < width; ++x) out[x] = sentinel(lv, x);
  return out;
}

cudaError_t copy_level(const Level1D& level,
                       std::vector<uint2>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(host.data(), level.width * sizeof(uint2), level.width, 1);
  params.extent = make_cudaExtent(level.width, 1, 1);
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

void dump_all_levels(const std::array<Level1D, 3>& levels,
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
    std::vector<uint2> got(levels[lv].width);
    const cudaError_t err = copy_level(levels[lv], got, cudaMemcpyDeviceToHost);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_%s_D2H[level=%zu]", tag, lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
    if (std::fwrite(got.data(), sizeof(uint2), got.size(), bin_f) != got.size()) {
      std::fprintf(stderr, "FATAL: fwrite failed\n");
      std::exit(2);
    }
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
  FILE* obs_f = std::fopen((out_dir / "gb10_observed.txt").c_str(), "w");
  FILE* ctrl_f = std::fopen((out_dir / "gb10_wrong_level.txt").c_str(), "w");
  if (!status_f || !obs_f || !ctrl_f) {
    std::fprintf(stderr, "FATAL: could not open output files\n");
    return 2;
  }

  int device = 0;
  cudaDeviceProp prop{};
  fail_if_err(cudaGetDevice(&device), "cudaGetDevice");
  fail_if_err(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  std::fprintf(status_f, "# device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

  uint2* d_buf = nullptr;
  fail_if_err(cudaMalloc(&d_buf, 6 * sizeof(uint2)), "cudaMalloc");

  const auto channel = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(16, 0, 0), 3, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<Level1D, 3> levels{{{16}, {8}, {4}}};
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

    auto init = initial_level_texels(lv, levels[lv].width);
    err = copy_level(levels[lv], init, cudaMemcpyHostToDevice);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_init_H2D[level=%zu]", lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }
  std::fprintf(status_f, "distinct_level_handles=%d\n",
               (levels[0].handle != levels[1].handle && levels[1].handle != levels[2].handle &&
                levels[0].handle != levels[2].handle) ? 1 : 0);

  dump_all_levels(levels, "initial", status_f, out_dir / "gb10_initial.bin");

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

    surf1d_write_and_boundary_kernel<<<1, 32>>>(
        surf, kWriteX * static_cast<int>(sizeof(uint2)), kWriteValue, 1, d_buf);
    err = cudaGetLastError();
    log_status(status_f, "kernel_launch[level=1,x=3]", err);
    fail_if_err(err, "kernel_launch");

    err = cudaDeviceSynchronize();
    log_status(status_f, "cudaDeviceSynchronize[level=1,x=3]", err);
    fail_if_err(err, "cudaDeviceSynchronize");

    std::array<uint2, 6> obs{};
    err = cudaMemcpy(obs.data(), d_buf, 6 * sizeof(uint2), cudaMemcpyDeviceToHost);
    log_status(status_f, "cudaMemcpy_observed_D2H", err);
    fail_if_err(err, "cudaMemcpy_observed_D2H");

    err = cudaDestroySurfaceObject(surf);
    log_status(status_f, "cudaDestroySurfaceObject[level=1]", err);
    fail_if_err(err, "cudaDestroySurfaceObject");

    std::fprintf(obs_f,
                 "target level=1 x=3 pre=(%08x,%08x) post=(%08x,%08x) "
                 "zero=((%08x,%08x),(%08x,%08x)) clamp=((%08x,%08x),(%08x,%08x))\n",
                 obs[0].x, obs[0].y, obs[1].x, obs[1].y,
                 obs[2].x, obs[2].y, obs[3].x, obs[3].y,
                 obs[4].x, obs[4].y, obs[5].x, obs[5].y);
  }

  dump_all_levels(levels, "after_write", status_f, out_dir / "gb10_after_write.bin");

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // Wrong-level control on GB10 (redirect x=3 from Level 1 to Level 2)
  {
    cudaMipmappedArray_t cmip = nullptr;
    fail_if_err(cudaMallocMipmappedArray(&cmip, &channel, make_cudaExtent(16, 0, 0), 3, kFlags),
                "control alloc");
    std::array<Level1D, 3> clevels{{{16}, {8}, {4}}};
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      fail_if_err(cudaGetMipmappedArrayLevel(&clevels[lv].handle, cmip, static_cast<unsigned>(lv)),
                  "control level");
      auto init = initial_level_texels(lv, clevels[lv].width);
      fail_if_err(copy_level(clevels[lv], init, cudaMemcpyHostToDevice), "control init");
    }
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = clevels[kWrongLevel].handle;
    cudaSurfaceObject_t csurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&csurf, &cdesc), "control surf");
    surf1d_write_and_boundary_kernel<<<1, 32>>>(
        csurf, kWriteX * static_cast<int>(sizeof(uint2)), kWriteValue, 0, d_buf);
    fail_if_err(cudaGetLastError(), "control launch");
    fail_if_err(cudaDeviceSynchronize(), "control sync");
    fail_if_err(cudaDestroySurfaceObject(csurf), "control destroy");

    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      std::vector<uint2> got(clevels[lv].width);
      fail_if_err(copy_level(clevels[lv], got, cudaMemcpyDeviceToHost), "control D2H");
      auto exp = initial_level_texels(lv, clevels[lv].width);
      if (lv == kTargetLevel) exp[kWriteX] = kWriteValue;
      for (size_t x = 0; x < clevels[lv].width; ++x) {
        if (!eq2(got[x], exp[x])) {
          std::fprintf(ctrl_f, "level %zu x=%zu: expected (%08x,%08x), got (%08x,%08x)\n",
                       lv, x, exp[x].x, exp[x].y, got[x].x, got[x].y);
        }
      }
    }
    fail_if_err(cudaFreeMipmappedArray(cmip), "control free");
  }

  fail_if_err(cudaFree(d_buf), "cudaFree");
  std::fclose(status_f);
  std::fclose(obs_f);
  std::fclose(ctrl_f);
  std::puts("GB10 3-level 1D uint2 mipmap capture complete.");
  return 0;
}
