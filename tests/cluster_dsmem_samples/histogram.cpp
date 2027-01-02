// SPDX-License-Identifier: Apache-2.0
// The distributed-shared-memory histogram of the CUDA C++ Programming Guide ("Distributed Shared Memory"):
// each block of a cluster holds nbins / cluster_size bins; every thread adds 1 to the bin of its input through
// cluster.map_shared_rank, then the blocks add their bins to the global histogram. The kernel is the Guide's,
// except tid: the emulator has no cg::this_grid() yet, so tid is blockIdx.x * blockDim.x + threadIdx.x, which is
// what this_grid().thread_rank() gives for a 1D launch.
// Cluster sizes 2, 4, 8 and 12 (non-portable), 2 clusters each, 64 bins per block, 20,000 inputs including values
// below 0 and at or above nbins, which clamp. The control sends each bin to the next rank.
#include "launch.h"

namespace cg = cooperative_groups;
SAMPLE_SHARED(int, smem)

__global__ void clusterHist_kernel(int* bins, const int* __restrict__ input, int nbins, int bins_per_block,
                                   size_t array_size, int shift) {
  extern __shared__ int smem[];
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  cg::cluster_group cluster = cg::this_cluster();
  unsigned int clusterBlockRank = cluster.block_rank();
  int cluster_size = cluster.dim_blocks().x;
  for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) smem[i] = 0;
  cluster.sync();
  for (int i = tid; i < array_size; i += blockDim.x * gridDim.x) {
    int ldata = input[i];
    int binid = ldata;
    if (ldata < 0) binid = 0;
    else if (ldata >= nbins) binid = nbins - 1;
    int dst_block_rank = (int)(binid / bins_per_block);
    dst_block_rank = (dst_block_rank + shift) % cluster_size;  // 0, or 1 in the control
    int dst_offset = binid % bins_per_block;
    int* dst_smem = cluster.map_shared_rank(smem, dst_block_rank);
    atomicAdd(dst_smem + dst_offset, 1);
  }
  cluster.sync();
  int* lbins = bins + cluster.block_rank() * bins_per_block;
  for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) atomicAdd(&lbins[i], smem[i]);
  (void)clusterBlockRank;
}

int main(int argc, char** argv) {
  bool capture = false, shifted = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!shifted && std::strcmp(argv[i], "--shifted") == 0) shifted = true;
    else return 2;
  }
  sample::identify();
  constexpr int kPerBlock = 64;
  constexpr size_t kInputs = 20000;
  unsigned moved = 0, checked = 0;
  for (const unsigned size : {2u, 4u, 8u, 12u}) {
    const int nbins = kPerBlock * int(size);
    std::vector<int> input(kInputs);
    uint32_t x = 0x9E3779B9u * size;
    for (int& v : input) {
      x = x * 1664525u + 1013904223u;
      v = int(x >> 8) % (nbins + 40) - 20;  // a few below 0 and at or above nbins
    }
    const std::vector<int> bins = sample::launch(smem_region, clusterHist_kernel, dim3(2 * size), dim3(size), 128, kPerBlock * sizeof(int),
                                                 size_t(nbins), input, nbins, kPerBlock, kInputs, shifted ? 1 : 0);
    std::vector<int> want(nbins, 0), meant(nbins, 0);
    for (const int v : input) {
      const int bin = v < 0 ? 0 : v >= nbins ? nbins - 1 : v;
      ++meant[bin];
      const int rank = (bin / kPerBlock + (shifted ? 1 : 0)) % int(size);
      ++want[rank * kPerBlock + bin % kPerBlock];
    }
    if (capture) {
      std::printf("HIST %s %u", shifted ? "shifted" : "boundary", size);
      for (const int b : bins) std::printf(" %d", b);
      std::putchar('\n');
    }
    for (int b = 0; b < nbins; ++b) {
      ++checked;
      if (bins[b] != want[b]) {
        std::fprintf(stderr, "ERROR cluster size %u bin %d is %d, not %d\n", size, b, bins[b], want[b]);
        return 2;
      }
      moved += bins[b] != meant[b];
    }
  }
  if (shifted) {
    std::fprintf(stderr, "FAIL: %u of %u bins differ from the intended histogram\n", moved, checked);
    return moved ? 1 : 2;
  }
  sample::checked();
  std::printf("cluster_dsmem_sample_histogram: the Programming Guide's cluster histogram, cluster sizes 2, 4, 8 and 12, "
              "%u bins of 80,000 inputs\n", checked);
  return 0;
}
