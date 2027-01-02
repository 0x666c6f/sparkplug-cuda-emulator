// SPDX-License-Identifier: Apache-2.0
// An all-gather through distributed shared memory over 1-D, 2-D and 3-D clusters: each block writes 32 words into
// its shared memory, and after cluster.sync() every block copies the words of every rank, in rank order, through
// cluster.map_shared_rank into its own shared memory and writes them out. Rank r of a cluster of shape (X, Y, Z) is
// the block at (r % X, r / X % Y, r / (X * Y)) of that cluster. Shapes (4,1,1), (2,2,1), (4,2,1), (2,2,2), (3,4,1)
// and (2,3,2), the last two with 12 blocks (non-portable), 2 clusters each along x.
// The control --rotated gathers rank (r + 1) % size into slot r.
#include "launch.h"

namespace cg = cooperative_groups;
SAMPLE_SHARED(uint32_t, gather)

constexpr unsigned kThreads = 128, kWords = 32;

__host__ __device__ inline uint32_t word(unsigned block, unsigned i) {
  uint32_t x = block * 0x01000193u + i * 0x9E3779B9u + 0x2545F491u;
  x ^= x >> 15, x *= 0x2C1B3C6Du, x ^= x >> 12;
  return x;
}

__global__ void cluster_allgather(uint32_t* out, const uint32_t* unused, int rotated) {
  (void)unused;
  extern __shared__ uint32_t gather[];  // [0, 32) own words, [32, 32 + 32 * size) the gathered words
  cg::cluster_group cluster = cg::this_cluster();
  const unsigned t = threadIdx.x, size = cluster.num_blocks();
  const unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (t < kWords) gather[t] = word(block, t);
  cluster.sync();
  for (unsigned j = t; j < size * kWords; j += kThreads) {
    const unsigned from = (j / kWords + (rotated ? 1u : 0u)) % size;
    gather[kWords + j] = cluster.map_shared_rank(gather, int(from))[j % kWords];
  }
  __syncthreads();
  for (unsigned j = t; j < size * kWords; j += kThreads) out[block * size * kWords + j] = gather[kWords + j];
  cluster.sync();  // no block leaves while another may still read its words
}

int main(int argc, char** argv) {
  bool capture = false, rotated = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!rotated && std::strcmp(argv[i], "--rotated") == 0) rotated = true;
    else return 2;
  }
  sample::identify();
  unsigned moved = 0, checked = 0;
  const dim3 shapes[] = {dim3(4, 1, 1), dim3(2, 2, 1), dim3(4, 2, 1), dim3(2, 2, 2), dim3(3, 4, 1), dim3(2, 3, 2)};
  for (const dim3 c : shapes) {
    const unsigned size = c.x * c.y * c.z;
    const dim3 grid(2 * c.x, c.y, c.z);
    const unsigned blocks = grid.x * grid.y * grid.z;
    const std::vector<uint32_t> none;
    const std::vector<uint32_t> out = sample::launch(gather_region, cluster_allgather, grid, c, kThreads,
                                                     (kWords + size * kWords) * sizeof(uint32_t),
                                                     size_t(blocks) * size * kWords, none, rotated ? 1 : 0);
    for (unsigned bz = 0; bz < grid.z; ++bz)
      for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
          const unsigned block = bx + grid.x * (by + grid.y * bz), ox = bx - bx % c.x;
          uint64_t digest = 0;
          for (unsigned j = 0; j < size * kWords; ++j) {
            const unsigned r = j / kWords, rr = (r + 1) % size;
            const auto at = [&](unsigned q) { return ox + q % c.x + grid.x * (q / c.x % c.y + grid.y * (q / (c.x * c.y))); };
            const uint32_t want = word(at(rotated ? rr : r), j % kWords), meant = word(at(r), j % kWords);
            const uint32_t got = out[size_t(block) * size * kWords + j];
            digest = digest * 1000003u + got;
            ++checked;
            if (got != want) {
              std::fprintf(stderr, "ERROR cluster (%u,%u,%u) block %u word %u is %08x, not %08x\n", c.x, c.y, c.z, block,
                           j, got, want);
              return 2;
            }
            moved += got != meant;
          }
          if (capture) std::printf("GATHER %s %u,%u,%u %u %016llx\n", rotated ? "rotated" : "ranked", c.x, c.y, c.z, block,
                                   static_cast<unsigned long long>(digest));
        }
  }
  if (rotated) {
    std::fprintf(stderr, "FAIL: %u of %u words differ from the intended all-gather\n", moved, checked);
    return moved ? 1 : 2;
  }
  sample::checked();
  std::printf("cluster_dsmem_sample_allgather: every block gathered every rank of 1-D, 2-D and 3-D clusters of 4 to 12 "
              "blocks, %u words\n", checked);
  return 0;
}
