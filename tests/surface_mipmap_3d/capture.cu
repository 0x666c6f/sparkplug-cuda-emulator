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

struct Level3D {
  size_t width;
  size_t height;
  size_t depth;
  cudaArray_t handle = nullptr;

  size_t slice_words() const { return width * height; }
  size_t total_words() const { return width * height * depth; }
};

__global__ void surf3d_write_kernel(cudaSurfaceObject_t surf_obj,
                                    int byte_x,
                                    int y,
                                    int z,
                                    uint32_t replacement,
                                    int mode_int,
                                    uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const auto mode = static_cast<cudaSurfaceBoundaryMode>(mode_int);
  if (mode == cudaBoundaryModeZero) {
    out_observed[0] = surf3Dread<unsigned>(surf_obj, byte_x, y, z, cudaBoundaryModeZero);
    surf3Dwrite(replacement, surf_obj, byte_x, y, z, cudaBoundaryModeZero);
    unsigned post = 0;
    surf3Dread(&post, surf_obj, byte_x, y, z, cudaBoundaryModeZero);
    out_observed[1] = post;
  } else if (mode == cudaBoundaryModeClamp) {
    out_observed[0] = surf3Dread<unsigned>(surf_obj, byte_x, y, z, cudaBoundaryModeClamp);
    surf3Dwrite(replacement, surf_obj, byte_x, y, z, cudaBoundaryModeClamp);
    unsigned post = 0;
    surf3Dread(&post, surf_obj, byte_x, y, z, cudaBoundaryModeClamp);
    out_observed[1] = post;
  } else {
    out_observed[0] = surf3Dread<unsigned>(surf_obj, byte_x, y, z, cudaBoundaryModeTrap);
    surf3Dwrite(replacement, surf_obj, byte_x, y, z, cudaBoundaryModeTrap);
    unsigned post = 0;
    surf3Dread(&post, surf_obj, byte_x, y, z, cudaBoundaryModeTrap);
    out_observed[1] = post;
  }
}

__global__ void surf3d_boundary_reads_kernel(cudaSurfaceObject_t surf_obj, uint32_t* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out[0] = surf3Dread<unsigned>(surf_obj, 1 * 4, 2, -1, cudaBoundaryModeZero);
  out[1] = surf3Dread<unsigned>(surf_obj, 2 * 4, 1, 4, cudaBoundaryModeZero);
  out[2] = surf3Dread<unsigned>(surf_obj, 4 * 4, 0, 0, cudaBoundaryModeZero);
  out[3] = surf3Dread<unsigned>(surf_obj, 1 * 4, 2, -1, cudaBoundaryModeClamp);
  out[4] = surf3Dread<unsigned>(surf_obj, 2 * 4, 1, 4, cudaBoundaryModeClamp);
}

uint32_t sentinel(size_t level, size_t z, size_t cell) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (z + 1) + cell);
}

std::vector<uint32_t> initial_level_words(size_t lv, const Level3D& spec) {
  std::vector<uint32_t> words(spec.total_words());
  for (size_t z = 0; z < spec.depth; ++z) {
    for (size_t cell = 0; cell < spec.slice_words(); ++cell) {
      words[z * spec.slice_words() + cell] = sentinel(lv, z, cell);
    }
  }
  return words;
}

cudaError_t copy_level(const Level3D& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.width * sizeof(uint32_t), level.width, level.height);
  params.extent = make_cudaExtent(level.width, level.height, level.depth);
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

void dump_both_levels(const std::array<Level3D, 2>& levels,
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

std::array<uint32_t, 2> run_write(cudaSurfaceObject_t surf,
                                  int x,
                                  int y,
                                  int z,
                                  uint32_t val,
                                  cudaSurfaceBoundaryMode mode,
                                  uint32_t* d_obs) {
  surf3d_write_kernel<<<1, 32>>>(
      surf, x * static_cast<int>(sizeof(uint32_t)), y, z, val, static_cast<int>(mode), d_obs);
  fail_if_err(cudaGetLastError(), "surf3d_write_kernel launch");
  fail_if_err(cudaDeviceSynchronize(), "surf3d_write_kernel sync");
  std::array<uint32_t, 2> obs{};
  fail_if_err(cudaMemcpy(obs.data(), d_obs, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "obs D2H");
  return obs;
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
    std::fprintf(stderr, "FATAL: could not open output files\n");
    return 2;
  }

  int device = 0;
  cudaDeviceProp prop{};
  fail_if_err(cudaGetDevice(&device), "cudaGetDevice");
  fail_if_err(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  std::fprintf(status_f, "# device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

  uint32_t* d_buf = nullptr;
  fail_if_err(cudaMalloc(&d_buf, 8 * sizeof(uint32_t)), "cudaMalloc");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);

  // Refused forms on GB10 CUDA 13.5
  {
    cudaMipmappedArray_t bad = nullptr;
    log_status(status_f, "refused_3D_textureGather",
               cudaMallocMipmappedArray(&bad, &channel, make_cudaExtent(4, 4, 4), 2,
                                        cudaArraySurfaceLoadStore | cudaArrayTextureGather));
    (void)cudaGetLastError();
    log_status(status_f, "refused_3D_height0",
               cudaMallocMipmappedArray(&bad, &channel, make_cudaExtent(4, 0, 4), 2, kFlags));
    (void)cudaGetLastError();
  }

  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(4, 4, 4), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  {
    cudaArray_t bad_lv = nullptr;
    log_status(status_f, "refused_level_oob", cudaGetMipmappedArrayLevel(&bad_lv, mipmap, 2));
    (void)cudaGetLastError();
  }

  std::array<Level3D, 2> levels{{{4, 4, 4}, {2, 2, 2}}};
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

    auto init = initial_level_words(lv, levels[lv]);
    err = copy_level(levels[lv], init, cudaMemcpyHostToDevice);
    std::snprintf(op, sizeof(op), "cudaMemcpy3D_init_H2D[level=%zu]", lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }
  dump_both_levels(levels, "initial", status_f, out_dir / "gb10_initial.bin", snap_txt_f);

  // Bind Level 0 and Level 1 via public cudaCreateSurfaceObject
  std::array<cudaSurfaceObject_t, 2> surfs{0, 0};
  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    char extra[128];
    cudaResourceDesc desc{};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = levels[lv].handle;
    err = cudaCreateSurfaceObject(&surfs[lv], &desc);
    std::snprintf(op, sizeof(op), "cudaCreateSurfaceObject[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra), "handle_non_zero=%d", surfs[lv] != 0 ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);

    cudaResourceDesc queried{};
    std::memset(&queried, 0xA5, sizeof(queried));
    err = cudaGetSurfaceObjectResourceDesc(&queried, surfs[lv]);
    std::snprintf(op, sizeof(op), "cudaGetSurfaceObjectResourceDesc[level=%zu]", lv);
    std::snprintf(extra, sizeof(extra), "resType=%d array_match=%d",
                  static_cast<int>(queried.resType),
                  queried.res.array.array == levels[lv].handle ? 1 : 0);
    log_status(status_f, op, err, extra);
    fail_if_err(err, op);
  }

  // First & last depth slices + Zero/Clamp boundary ops matching CPU fixture
  const auto o_first = run_write(surfs[0], 1, 2, 0, 0xdead0000u, cudaBoundaryModeTrap, d_buf);
  const auto o_last = run_write(surfs[0], 2, 1, 3, 0xbeef0003u, cudaBoundaryModeTrap, d_buf);
  const auto o_l1 = run_write(surfs[1], 1, 0, 1, 0x7fc00001u, cudaBoundaryModeTrap, d_buf);

  surf3d_boundary_reads_kernel<<<1, 32>>>(surfs[0], d_buf);
  fail_if_err(cudaGetLastError(), "boundary reads launch");
  fail_if_err(cudaDeviceSynchronize(), "boundary reads sync");
  std::array<uint32_t, 5> breads{};
  fail_if_err(cudaMemcpy(breads.data(), d_buf, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "breads D2H");

  (void)run_write(surfs[0], 0, 0, -1, 0xbad00001u, cudaBoundaryModeZero, d_buf);
  (void)run_write(surfs[0], 0, 0, 4, 0xbad00002u, cudaBoundaryModeZero, d_buf);
  (void)run_write(surfs[0], -1, -1, -1, 0xcafe0000u, cudaBoundaryModeClamp, d_buf);
  (void)run_write(surfs[0], 9, 9, 9, 0xcafe0003u, cudaBoundaryModeClamp, d_buf);

  std::fprintf(snap_txt_f, "writes first=(%08x->%08x) last=(%08x->%08x) l1=(%08x->%08x)\n",
               o_first[0], o_first[1], o_last[0], o_last[1], o_l1[0], o_l1[1]);
  std::fprintf(snap_txt_f, "boundary_reads zero=(%08x,%08x,%08x) clamp=(%08x,%08x)\n",
               breads[0], breads[1], breads[2], breads[3], breads[4]);

  for (size_t lv = 0; lv < levels.size(); ++lv) {
    char op[96];
    err = cudaDestroySurfaceObject(surfs[lv]);
    std::snprintf(op, sizeof(op), "cudaDestroySurfaceObject[level=%zu]", lv);
    log_status(status_f, op, err);
    fail_if_err(err, op);
  }

  dump_both_levels(levels, "after_writes", status_f, out_dir / "gb10_after_writes.bin", snap_txt_f);

  err = cudaFreeMipmappedArray(mipmap);
  log_status(status_f, "cudaFreeMipmappedArray", err);
  fail_if_err(err, "cudaFreeMipmappedArray");

  // Wrong-slice-stride control on GB10 (write z=2 instead of z=3 on Level 0)
  {
    cudaMipmappedArray_t cmip = nullptr;
    fail_if_err(cudaMallocMipmappedArray(&cmip, &channel, make_cudaExtent(4, 4, 4), 2, kFlags),
                "control alloc");
    std::array<Level3D, 2> clevels{{{4, 4, 4}, {2, 2, 2}}};
    for (size_t lv = 0; lv < clevels.size(); ++lv) {
      fail_if_err(cudaGetMipmappedArrayLevel(&clevels[lv].handle, cmip, static_cast<unsigned>(lv)),
                  "control level");
      auto init = initial_level_words(lv, clevels[lv]);
      fail_if_err(copy_level(clevels[lv], init, cudaMemcpyHostToDevice), "control init");
    }
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = clevels[0].handle;
    cudaSurfaceObject_t csurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&csurf, &cdesc), "control surf");
    (void)run_write(csurf, 1, 2, 0, 0xdead0000u, cudaBoundaryModeTrap, d_buf);
    const auto bad_obs = run_write(csurf, 2, 1, 2, 0xbeef0003u, cudaBoundaryModeTrap, d_buf);  // wrong slice z=2
    fail_if_err(cudaDestroySurfaceObject(csurf), "control destroy");
    std::fprintf(ctrl_f, "wrong_stride_pre_read=%08x write=beef0003 post_read=%08x\n",
                 bad_obs[0], bad_obs[1]);
    std::vector<uint32_t> got(clevels[0].total_words(), 0);
    fail_if_err(copy_level(clevels[0], got, cudaMemcpyDeviceToHost), "control D2H");
    auto exp = initial_level_words(0, clevels[0]);
    exp[0 * 16 + 2 * 4 + 1] = 0xdead0000u;
    exp[3 * 16 + 1 * 4 + 2] = 0xbeef0003u;
    for (size_t z = 0; z < 4; ++z) {
      for (size_t cell = 0; cell < 16; ++cell) {
        const size_t idx = z * 16 + cell;
        if (got[idx] != exp[idx]) {
          std::fprintf(ctrl_f, "level 0 slice %zu cell (%zu,%zu): expected %08x, got %08x\n",
                       z, cell % 4, cell / 4, exp[idx], got[idx]);
        }
      }
    }
    fail_if_err(cudaFreeMipmappedArray(cmip), "control free");
  }

  fail_if_err(cudaFree(d_buf), "cudaFree");
  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(ctrl_f);
  std::puts("GB10 3D mipmap surface-object capture complete.");
  return 0;
}
