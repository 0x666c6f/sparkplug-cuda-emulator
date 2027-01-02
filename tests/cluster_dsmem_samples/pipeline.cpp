// SPDX-License-Identifier: Apache-2.0
// A producer/consumer ring through distributed shared memory with split cluster barriers and a double buffer.
// In round k each block (the producer) writes 128 words into buffer k % 2 of its own shared memory, arrives on the
// cluster barrier and waits; then it consumes the words that rank (r + 1) % size produced in round k, through
// cluster.map_shared_rank, folding them into a running digest. Buffer k % 2 is written again only in round k + 2,
// after the barrier of round k + 1, which every consumer of round k has passed: the double buffer needs one barrier
// per round. Cluster sizes 2, 4, 8 and 12 (non-portable), 2 clusters each, 6 rounds.
// The control --unsynced consumes before waiting on the barrier, which the emulator's race check has to stop.
#include "launch.h"

namespace cg = cooperative_groups;
SAMPLE_SHARED(uint32_t, ring)

constexpr unsigned kThreads = 128, kRounds = 6;

__host__ __device__ inline uint32_t produce(unsigned block, unsigned round, unsigned t, uint32_t seed) {
  uint32_t x = seed ^ (block * 0x9E3779B9u) ^ (round * 0x85EBCA6Bu) ^ (t * 0xC2B2AE35u);
  x ^= x >> 16, x *= 0x7FEB352Du, x ^= x >> 15, x *= 0x846CA68Bu, x ^= x >> 16;
  return x;
}

__global__ void cluster_pipeline(uint32_t* out, const uint32_t* seed, int unsynced) {
  extern __shared__ uint32_t ring[];
  cg::cluster_group cluster = cg::this_cluster();
  const unsigned t = threadIdx.x, rank = cluster.block_rank(), size = cluster.num_blocks();
  const unsigned next = (rank + 1) % size;
  const uint32_t* peer = cluster.map_shared_rank(ring, int(next));
  uint32_t digest = 0;
  for (unsigned k = 0; k < kRounds; ++k) {
    ring[(k % 2) * kThreads + t] = produce(blockIdx.x, k, t, seed[0]);
    cluster.barrier_arrive();
    if (!unsynced) cluster.barrier_wait();
    const uint32_t got = peer[(k % 2) * kThreads + (t * 5 + k) % kThreads];
    digest = digest * 0x01000193u ^ got;
    if (unsynced) cluster.barrier_wait();
  }
  out[blockIdx.x * kThreads + t] = digest;
  cluster.sync();  // the last round's buffer stays readable until every consumer is done
}

int main(int argc, char** argv) {
  bool capture = false, unsynced = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!unsynced && std::strcmp(argv[i], "--unsynced") == 0) unsynced = true;
    else return 2;
  }
  sample::identify();
  unsigned checked = 0;
  for (const unsigned size : {2u, 4u, 8u, 12u}) {
    const unsigned blocks = 2 * size;
    const std::vector<uint32_t> seed{0x5EEDu + size};
    const std::vector<uint32_t> out = sample::launch(ring_region, cluster_pipeline, dim3(blocks), dim3(size), kThreads,
                                                     2 * kThreads * sizeof(uint32_t), size_t(blocks) * kThreads, seed,
                                                     unsynced ? 1 : 0);
    if (capture) {
      for (unsigned b = 0; b < blocks; ++b) {
        std::printf("PIPE %u %u", size, b);
        for (unsigned t = 0; t < kThreads; t += 16) std::printf(" %08x", out[b * kThreads + t]);
        uint64_t sum = 0;
        for (unsigned t = 0; t < kThreads; ++t) sum = sum * 1000003u + out[b * kThreads + t];
        std::printf(" %016llx\n", static_cast<unsigned long long>(sum));
      }
    }
    for (unsigned b = 0; b < blocks; ++b) {
      const unsigned rank = b % size, from = b - rank + (rank + 1) % size;
      for (unsigned t = 0; t < kThreads; ++t) {
        uint32_t digest = 0;
        for (unsigned k = 0; k < kRounds; ++k) digest = digest * 0x01000193u ^ produce(from, k, (t * 5 + k) % kThreads, seed[0]);
        ++checked;
        if (out[b * kThreads + t] != digest) {
          std::fprintf(stderr, "ERROR cluster size %u block %u thread %u digest %08x, not %08x\n", size, b, t,
                       out[b * kThreads + t], digest);
          return 1;
        }
      }
    }
  }
  sample::checked();
  std::printf("cluster_dsmem_sample_pipeline: a 6-round double-buffered producer/consumer ring for cluster sizes 2, 4, 8 "
              "and 12, %u digests\n", checked);
  return 0;
}
