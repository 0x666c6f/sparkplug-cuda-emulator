// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;

// Tile metadata in blocks of 1, 3 and 5 warps: static tiles of every width,
// their halves, dynamic tiles through thread_group, and a sync on each.
constexpr unsigned words = 48, launches = 3, max_threads = 160;
constexpr unsigned shapes[launches] = {32, 96, 160};

template <unsigned N>
__device__ void tile_words(std::uint32_t* p, const cg::thread_block& block) {
  const auto tile = cg::tiled_partition<N>(block);
  p[0] = tile.thread_rank();
  p[1] = tile.size();
  p[2] = tile.meta_group_rank();
  p[3] = tile.meta_group_size();
  tile.sync();
  if constexpr (N > 1) {
    const auto half = cg::tiled_partition<N / 2>(tile);
    p[4] = half.meta_group_rank() | (half.meta_group_size() << 8) | (half.thread_rank() << 16);
  } else {
    p[4] = 0xffffffffu;
  }
  const cg::thread_group dyn = cg::tiled_partition(block, N);
  p[5] = unsigned(dyn.thread_rank()) | (unsigned(dyn.size()) << 16);
  dyn.sync();
  p[6] = unsigned(cg::thread_rank(tile)) | (unsigned(cg::group_size(tile)) << 16);
  p[7] = tile.num_threads();
}

__global__ void sweep(std::uint32_t* out) {
  const auto block = cg::this_thread_block();
  std::uint32_t* p = out + threadIdx.x * words;
  tile_words<1>(p, block);
  tile_words<2>(p + 8, block);
  tile_words<4>(p + 16, block);
  tile_words<8>(p + 24, block);
  tile_words<16>(p + 32, block);
  tile_words<32>(p + 40, block);
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char**) {
  if (argc > 2) return 2;
  const bool fault = argc == 2;  // control: the 3-warp launch runs with 4 warps
  static std::uint32_t out[launches][max_threads * words];
  for (unsigned l = 0; l < launches; ++l)
    for (unsigned i = 0; i < max_threads * words; ++i) out[l][i] = 0xa5a50000u + i + (l << 24);
  for (unsigned l = 0; l < launches; ++l) {
    const unsigned threads = fault && l == 1 ? 128 : shapes[l];
#ifdef __CUDACC__
    std::uint32_t* device;
    check(cudaMalloc(&device, sizeof out[l]));
    check(cudaMemcpy(device, out[l], sizeof out[l], cudaMemcpyHostToDevice));
    sweep<<<1, threads>>>(device);
    check(cudaGetLastError());
    check(cudaMemcpy(out[l], device, sizeof out[l], cudaMemcpyDeviceToHost));
    check(cudaFree(device));
#else
    alignas(128) static unsigned char region[8192];
    emu::shared_region(region, sizeof region);
    std::uint32_t* o = out[l];
    emu::run_grid(1, threads, 0, [&] { sweep(o); });
#endif
  }
  return std::fwrite(out, sizeof out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
