// SPDX-License-Identifier: Apache-2.0
// grid_group's dim_clusters, num_clusters, cluster_index and cluster_rank in cluster launches of five shapes and in a
// launch without clusters. Each block also reads a word that the next block of its cluster published.
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cg = cooperative_groups;
namespace {
constexpr unsigned threads = 32, words = 16;
#ifndef __CUDACC__
alignas(128) thread_local unsigned window[threads + 4096 / sizeof(unsigned)];
#endif

__device__ void xyz(unsigned* p, dim3 d) {
  p[0] = d.x;
  p[1] = d.y;
  p[2] = d.z;
}

__global__ void query(unsigned* out, bool clustered, bool early_read) {
  extern __shared__ unsigned window[];
  const cg::grid_group grid = cg::this_grid();
  const unsigned t = threadIdx.x;
  const unsigned long long b = grid.block_rank();
  unsigned* row = out + (b * threads + t) * words;
  xyz(row, grid.dim_clusters());
  const unsigned long long clusters = grid.num_clusters();
  row[3] = static_cast<unsigned>(clusters), row[4] = static_cast<unsigned>(clusters >> 32);
  xyz(row + 5, grid.cluster_index());
  const unsigned long long rank = grid.cluster_rank();
  row[8] = static_cast<unsigned>(rank), row[9] = static_cast<unsigned>(rank >> 32);
  xyz(row + 10, grid.block_index());
  row[13] = static_cast<unsigned>(b);
  if (!clustered) {
    row[14] = row[15] = 0;
    return;
  }
  // Each block publishes its cluster rank, then reads the next block of the same cluster.
  const auto cluster = cg::this_cluster();
  window[t] = 0x40000000u | static_cast<unsigned>(rank) << 16 | cluster.block_rank() << 8 | t;
  if (!early_read) cluster.sync();
  const unsigned next = (cluster.block_rank() + 1) % cluster.num_blocks();
  row[14] = cluster.map_shared_rank(window, next)[t ^ 7];
  row[15] = cluster.block_rank();
  cluster.sync();
}

struct Shape {
  dim3 grid, cluster;
};
const Shape shapes[] = {{dim3(4, 3, 2), dim3(2, 1, 1)}, {dim3(2, 4, 2), dim3(1, 2, 2)}, {dim3(6, 2, 1), dim3(3, 2, 1)},
                        {dim3(8, 1, 1), dim3(8, 1, 1)}, {dim3(3, 3, 3), dim3(1, 1, 3)}, {dim3(3, 2, 2), dim3(0, 0, 0)}};
}  // namespace

#ifdef __CUDACC__
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)
#endif

int main(int argc, char** argv) {
  // early-read: the CPU build alone, the peer word read without the cluster sync before it.
  const bool early_read = argc == 2 && !strcmp(argv[1], "early-read");
  if (argc > 2 || (argc == 2 && !early_read)) return 2;
#ifdef __CUDACC__
  if (early_read) return 2;
#else
  const auto region = [] { emu::shared_region(window, sizeof window); };
  region();
  emu::blocks_together(8, region);  // the largest cluster below has 8 blocks
#endif
  for (const Shape& s : shapes) {
    const bool clustered = s.cluster.x != 0;
    const unsigned blocks = s.grid.x * s.grid.y * s.grid.z;
    std::vector<unsigned> result(blocks * threads * words);
    const size_t bytes = result.size() * sizeof(unsigned);
#ifdef __CUDACC__
    unsigned* dev;
    CHECK(cudaMalloc(&dev, bytes));
    CHECK(cudaMemset(dev, 0xdd, bytes));
    if (clustered) {
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim = {s.cluster.x, s.cluster.y, s.cluster.z};
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = s.grid;
      cfg.blockDim = threads;
      cfg.dynamicSmemBytes = threads * sizeof(unsigned);
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      CHECK(cudaLaunchKernelEx(&cfg, query, dev, true, false));
    } else {
      query<<<s.grid, threads, threads * sizeof(unsigned)>>>(dev, false, false);
      CHECK(cudaGetLastError());
    }
    CHECK(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dev));
#else
    if (clustered)
      emu::run_grid(s.grid, threads, s.cluster, threads * sizeof(unsigned), [&] { query(result.data(), true, early_read); });
    else
      emu::run_grid(s.grid, threads, threads * sizeof(unsigned), [&] { query(result.data(), false, false); });
#endif
    if (fwrite(result.data(), 1, bytes, stdout) != bytes) return 1;
  }
  return fflush(stdout) ? 1 : 0;
}
