// SPDX-License-Identifier: Apache-2.0
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kWords = 8;
constexpr unsigned kInbox = 2;

__shared__ uint32_t words[kWords];

struct Record {
  uint32_t words[kWords];
  bool mapping_ok;
};

#ifndef __CUDACC__
alignas(128) thread_local uint32_t backing[2048];
void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}
#endif

__host__ __device__ uint32_t initial_word(unsigned bid, unsigned slot) {
  return 0x61000000u | (bid << 8) | slot;
}

__host__ __device__ uint32_t sent_word(unsigned cluster, unsigned rank, unsigned slot) {
  return 0xaf000000u | (cluster << 16) | (rank << 8) | slot;
}

KERNEL void store_kernel(Record* records, bool wrong_peer) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const auto cluster = __clusterIdx();
  const auto cluster_grid = __clusterGridDimInClusters();
  const unsigned cid = cluster.x + cluster_grid.x * (cluster.y + cluster_grid.y * cluster.z);
  const unsigned rank = __clusterRelativeBlockRank();
  const unsigned size = __clusterSizeInBlocks();

  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < kWords; ++slot) {
      words[slot] = initial_word(bid, slot);
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    bool mapping_ok = true;
    if (rank != 0 && rank != size - 1) {
      // Both routes are permutations of the interior ranks, so the control
      // still has one writer per destination. Step back twice to find the
      // relay, then remap that address to the next rank after the writer.
      const unsigned interior = size - 2;
      const unsigned first_rank = 1 + (rank + interior - 3) % interior;
      const unsigned final_rank = 1 + rank % interior;
      auto* local = &words[kInbox];
      auto* first = static_cast<uint32_t*>(__cluster_map_shared_rank(local, first_rank));
      auto* final = static_cast<uint32_t*>(__cluster_map_shared_rank(first, final_rank));
      mapping_ok = first != local && final != local && first != final &&
                   __isClusterShared(first) && __isClusterShared(final) &&
                   !__isCtaShared(first) && !__isCtaShared(final) &&
                   __cluster_query_shared_rank(first) == first_rank &&
                   __cluster_query_shared_rank(final) == final_rank;
      if (mapping_ok) {
        auto* inbox = wrong_peer ? first : final;
        inbox[0] = sent_word(cid, rank, kInbox);
        inbox[1] = sent_word(cid, rank, kInbox + 1);
      }
    }
    records[bid].mapping_ok = mapping_ok;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < kWords; ++slot) {
      records[bid].words[slot] = words[slot];
    }
  }
}

bool capture = false;

// --capture: one line per block, the control flag, the shape, the block, whether the mapping held, the words.
void print_records(const char* shape, bool wrong_peer, const std::vector<Record>& records) {
  for (unsigned bid = 0; bid < records.size(); ++bid) {
    const Record& record = records[bid];
    std::printf("BLOCK %s %s %u %u", wrong_peer ? "control" : "exact", shape, bid, static_cast<unsigned>(record.mapping_ok));
    for (uint32_t word : record.words) std::printf(" %08x", static_cast<unsigned>(word));
    std::putchar('\n');
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

int check(const Shape& shape, bool wrong_peer) {
  const auto g = shape.grid;
  const auto c = shape.cluster;
  const unsigned size = c.x * c.y * c.z;
  const unsigned blocks = g.x * g.y * g.z;
  std::vector<Record> records(blocks);
#ifndef __CUDACC__
  register_shared();
  emu::blocks_together(size, register_shared);
#endif

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = c.x;
  attr.val.clusterDim.y = c.y;
  attr.val.clusterDim.z = c.z;
  const cudaLaunchConfig_t cfg{g, dim3(32, 1, 1), 0, nullptr, &attr, 1};
#ifdef __CUDACC__
  Record* launch_records = nullptr;
  if (cudaMalloc(&launch_records, blocks * sizeof(Record)) != cudaSuccess ||
      cudaMemset(launch_records, 0, blocks * sizeof(Record)) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: allocation failed\n", shape.name);
    return 2;
  }
#else
  Record* launch_records = records.data();
#endif
  if (cudaLaunchKernelEx(&cfg, store_kernel, launch_records, wrong_peer) != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: launch failed\n", shape.name);
    return 2;
  }
#ifdef __CUDACC__
  const bool copied = cudaDeviceSynchronize() == cudaSuccess &&
                      cudaMemcpy(records.data(), launch_records, blocks * sizeof(Record), cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(launch_records);
  if (!copied) {
    std::fprintf(stderr, "ERROR %s: kernel failed\n", shape.name);
    return 2;
  }
#endif
  if (capture) print_records(shape.name, wrong_peer, records);

  unsigned payload_mismatches = 0;
  unsigned untouched_mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned cid = x / c.x + (g.x / c.x) * (y / c.y + (g.y / c.y) * (z / c.z));
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    if (!records[bid].mapping_ok) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping failed\n", shape.name, bid);
      return 2;
    }
    const unsigned sender = rank == 1 ? size - 2 : rank - 1;
    for (unsigned slot = 0; slot < kWords; ++slot) {
      const bool changed = rank != 0 && rank != size - 1 && (slot == kInbox || slot == kInbox + 1);
      const uint32_t expected = changed ? sent_word(cid, sender, slot) : initial_word(bid, slot);
      if (records[bid].words[slot] == expected) continue;
      if (changed) {
        ++payload_mismatches;
      } else {
        ++untouched_mismatches;
      }
    }
  }
  if (untouched_mismatches != 0) {
    std::fprintf(stderr, "ERROR %s: %u untouched words changed\n", shape.name, untouched_mismatches);
    return 2;
  }
  if (payload_mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u destination payload words differ\n", shape.name, payload_mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_peer = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!wrong_peer && std::strcmp(argv[i], "--wrong-peer-control") == 0) {
      wrong_peer = true;
    } else {
      return 2;
    }
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  if (cudaGetDeviceProperties(&device, 0) != cudaSuccess || device.major != 12 || device.minor != 1 ||
      !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  const Shape cases[] = {
      {"1x2x4", dim3(2, 2, 4), dim3(1, 2, 4)},
      {"4x2x1", dim3(4, 4, 1), dim3(4, 2, 1)},
      {"1x3x2", dim3(2, 3, 2), dim3(1, 3, 2)},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, wrong_peer);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_interior_store: 3 cases, 44 blocks, 0 mismatches");
  }
  return result;
}
