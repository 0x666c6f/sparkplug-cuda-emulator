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

constexpr size_t kLayers = 4;
constexpr unsigned kFlags = cudaArrayLayered | cudaArraySurfaceLoadStore;

struct Level1DLayered {
  size_t width;
  cudaArray_t handle = nullptr;

  size_t total_words() const { return width * kLayers; }
};

__global__ void surf1d_layered_write_kernel(cudaSurfaceObject_t surf_obj,
                                            int byte_x,
                                            int layer,
                                            uint32_t replacement,
                                            uint32_t* out_observed) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  out_observed[0] = surf1DLayeredread<unsigned>(surf_obj, byte_x, layer);
  surf1DLayeredwrite(replacement, surf_obj, byte_x, layer);
  unsigned post = 0;
  surf1DLayeredread(&post, surf_obj, byte_x, layer);
  out_observed[1] = post;
}

uint32_t sentinel(size_t level, size_t layer, size_t x) {
  return static_cast<uint32_t>(0x10000000u * (level + 1) + 0x01000000u * (layer + 1) + x);
}

std::vector<uint32_t> initial_level_words(size_t lv, const Level1DLayered& spec) {
  std::vector<uint32_t> words(spec.total_words());
  for (size_t layer = 0; layer < kLayers; ++layer) {
    for (size_t x = 0; x < spec.width; ++x) {
      words[layer * spec.width + x] = sentinel(lv, layer, x);
    }
  }
  return words;
}

cudaError_t copy_level(const Level1DLayered& level,
                       std::vector<uint32_t>& host,
                       cudaMemcpyKind direction) {
  cudaMemcpy3DParms params{};
  const auto host_ptr = make_cudaPitchedPtr(
      host.data(), level.width * sizeof(uint32_t), level.width, 1);
  params.extent = make_cudaExtent(level.width, 1, kLayers);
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

void dump_both_levels(const std::array<Level1DLayered, 2>& levels,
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
                                  int layer,
                                  uint32_t val,
                                  uint32_t* d_obs) {
  surf1d_layered_write_kernel<<<1, 32>>>(
      surf, x * static_cast<int>(sizeof(uint32_t)), layer, val, d_obs);
  fail_if_err(cudaGetLastError(), "surf1d_layered_write_kernel launch");
  fail_if_err(cudaDeviceSynchronize(), "surf1d_layered_write_kernel sync");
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
  FILE* ctrl_f = std::fopen((out_dir / "gb10_wrong_layer.txt").c_str(), "w");
  if (!status_f || !snap_txt_f || !ctrl_f) {
    std::fprintf(stderr, "FATAL: could not open output files\n");
    return 2;
  }

  int device = 0;
  cudaDeviceProp prop{};
  fail_if_err(cudaGetDevice(&device), "cudaGetDevice");
  fail_if_err(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  std::fprintf(status_f, "# device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

  uint32_t* d_obs = nullptr;
  fail_if_err(cudaMalloc(&d_obs, 2 * sizeof(uint32_t)), "cudaMalloc");

  const auto channel = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaMipmappedArray_t mipmap = nullptr;
  cudaError_t err = cudaMallocMipmappedArray(&mipmap, &channel, make_cudaExtent(8, 0, kLayers), 2, kFlags);
  log_status(status_f, "cudaMallocMipmappedArray", err,
             mipmap != nullptr ? "handle_non_null=1" : "handle_non_null=0");
  fail_if_err(err, "cudaMallocMipmappedArray");

  std::array<Level1DLayered, 2> levels{{{8}, {4}}};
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
  std::fprintf(status_f, "distinct_level_handles=%d\n",
               levels[0].handle != levels[1].handle ? 1 : 0);

  dump_both_levels(levels, "initial", status_f, out_dir / "gb10_initial.bin", snap_txt_f);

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

  const auto o_l0_first = run_write(surfs[0], 2, 0, 0xdead0000u, d_obs);
  const auto o_l0_last = run_write(surfs[0], 5, 3, 0xbeef0003u, d_obs);
  const auto o_l1_first = run_write(surfs[1], 1, 0, 0xcafe0000u, d_obs);
  const auto o_l1_last = run_write(surfs[1], 2, 3, 0x7fc00003u, d_obs);

  std::fprintf(snap_txt_f,
               "writes l0_first=(%08x->%08x) l0_last=(%08x->%08x) l1_first=(%08x->%08x) l1_last=(%08x->%08x)\n",
               o_l0_first[0], o_l0_first[1], o_l0_last[0], o_l0_last[1],
               o_l1_first[0], o_l1_first[1], o_l1_last[0], o_l1_last[1]);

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

  // Wrong-layer control on GB10 (redirect level 0 layer 3 write to layer 2)
  {
    cudaMipmappedArray_t cmip = nullptr;
    fail_if_err(cudaMallocMipmappedArray(&cmip, &channel, make_cudaExtent(8, 0, kLayers), 2, kFlags),
                "control alloc");
    Level1DLayered cl0{8};
    fail_if_err(cudaGetMipmappedArrayLevel(&cl0.handle, cmip, 0), "control level 0");
    auto init = initial_level_words(0, cl0);
    fail_if_err(copy_level(cl0, init, cudaMemcpyHostToDevice), "control init");
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = cl0.handle;
    cudaSurfaceObject_t csurf = 0;
    fail_if_err(cudaCreateSurfaceObject(&csurf, &cdesc), "control surf");
    (void)run_write(csurf, 2, 0, 0xdead0000u, d_obs);
    const auto bad_obs = run_write(csurf, 5, 2, 0xbeef0003u, d_obs);  // wrong layer=2
    fail_if_err(cudaDestroySurfaceObject(csurf), "control destroy");
    std::fprintf(ctrl_f, "wrong_layer_pre_read=%08x write=beef0003 post_read=%08x\n",
                 bad_obs[0], bad_obs[1]);
    std::vector<uint32_t> got(cl0.total_words(), 0);
    fail_if_err(copy_level(cl0, got, cudaMemcpyDeviceToHost), "control D2H");
    auto exp = initial_level_words(0, cl0);
    exp[0 * 8 + 2] = 0xdead0000u;
    exp[3 * 8 + 5] = 0xbeef0003u;
    for (size_t layer = 0; layer < kLayers; ++layer) {
      for (size_t x = 0; x < 8; ++x) {
        const size_t idx = layer * 8 + x;
        if (got[idx] != exp[idx]) {
          std::fprintf(ctrl_f, "level 0 layer %zu cell %zu: expected %08x, got %08x\n",
                       layer, x, exp[idx], got[idx]);
        }
      }
    }
    fail_if_err(cudaFreeMipmappedArray(cmip), "control free");
  }

  fail_if_err(cudaFree(d_obs), "cudaFree");
  std::fclose(status_f);
  std::fclose(snap_txt_f);
  std::fclose(ctrl_f);
  std::puts("GB10 1D layered mipmap surface-object capture complete.");
  return 0;
}
