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

constexpr unsigned kOffset = 2;
__shared__ uint32_t words[5];

struct Record {
  uint32_t payload;
  uint32_t before;
  uint32_t after;
  uint32_t local;
  bool mapping_ok;
};

#ifndef __CUDACC__
alignas(128) thread_local uint32_t backing[2048];
void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}
#endif

__host__ __device__ uint32_t payload(unsigned cid, unsigned rank) {
  return 0x7d000000u | (cid << 16) | (rank << 8) | kOffset;
}

__host__ __device__ uint32_t guard(unsigned cid, unsigned slot) {
  return 0xc3000000u | (cid << 16) | slot;
}

KERNEL void remap_kernel(Record* records, bool wrong_peer) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const auto cluster = __clusterIdx();
  const auto cluster_grid = __clusterGridDimInClusters();
  const unsigned cid = cluster.x + cluster_grid.x * (cluster.y + cluster_grid.y * cluster.z);
  const unsigned rank = __clusterRelativeBlockRank();
  const unsigned size = __clusterSizeInBlocks();

  if (threadIdx.x == 0) {
    words[kOffset - 1] = guard(cid, kOffset - 1);
    words[kOffset] = payload(cid, rank);
    words[kOffset + 1] = guard(cid, kOffset + 1);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    // The first hop selects the low interior rank of opposite parity.
    // The second hop selects the highest same-parity interior rank other
    // than self. The two hops therefore always name different remote ranks.
    const unsigned parity = rank % 2;
    const unsigned first_rank = 1 + parity;
    unsigned final_rank = size - 2 - parity;
    if (final_rank == rank) final_rank -= 2;

    const auto* local = &words[kOffset];
    const auto* first = static_cast<const uint32_t*>(__cluster_map_shared_rank(local, first_rank));
    const auto* final = static_cast<const uint32_t*>(__cluster_map_shared_rank(first, final_rank));
    const auto* source = wrong_peer ? first : final;
    const bool mapping_ok =
        first != local && final != local && first != final &&
        __cluster_query_shared_rank(first) == first_rank &&
        __cluster_query_shared_rank(final) == final_rank &&
        __isClusterShared(first) && __isClusterShared(final) &&
        !__isCtaShared(first) && !__isCtaShared(final);
    records[bid] = {source[0], source[-1], source[1], *local, mapping_ok};
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

bool capture = false;

// --capture: one line per block, the control flag, the shape, the block, whether the mapping held, the words.
void print_records(const char* shape, bool wrong_peer, const std::vector<Record>& records) {
  for (unsigned bid = 0; bid < records.size(); ++bid) {
    const Record& record = records[bid];
    std::printf("BLOCK %s %s %u %u", wrong_peer ? "control" : "exact", shape, bid, static_cast<unsigned>(record.mapping_ok));
    std::printf(" %08x", static_cast<unsigned>(record.payload));
    std::printf(" %08x", static_cast<unsigned>(record.before));
    std::printf(" %08x", static_cast<unsigned>(record.after));
    std::printf(" %08x", static_cast<unsigned>(record.local));
    std::putchar('\n');
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
  const unsigned* final_ranks;
};

int check(const Shape& shape, bool wrong_peer) {
  const auto g = shape.grid;
  const auto c = shape.cluster;
  const unsigned blocks = g.x * g.y * g.z;
  std::vector<Record> records(blocks);
#ifndef __CUDACC__
  register_shared();
  emu::blocks_together(c.x * c.y * c.z, register_shared);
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
  if (cudaLaunchKernelEx(&cfg, remap_kernel, launch_records, wrong_peer) != cudaSuccess) {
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

  unsigned mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned cid = x / c.x + (g.x / c.x) * (y / c.y + (g.y / c.y) * (z / c.z));
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    const auto& rec = records[bid];
    if (!rec.mapping_ok || rec.local != payload(cid, rank) ||
        rec.before != guard(cid, kOffset - 1) || rec.after != guard(cid, kOffset + 1)) {
      std::fprintf(stderr, "ERROR %s block %u: rank or guard check failed\n", shape.name, bid);
      return 2;
    }
    if (rec.payload != payload(cid, shape.final_ranks[rank])) ++mismatches;
  }
  if (mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u remapped payloads differ\n", shape.name, mismatches);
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
  const unsigned ranks8[] = {6, 5, 6, 5, 6, 3, 4, 5};
  const unsigned ranks6[] = {4, 3, 4, 1, 2, 3};
  const Shape cases[] = {
      {"1x2x4", dim3(2, 2, 4), dim3(1, 2, 4), ranks8},
      {"4x2x1", dim3(4, 4, 1), dim3(4, 2, 1), ranks8},
      {"1x3x2", dim3(2, 3, 2), dim3(1, 3, 2), ranks6},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, wrong_peer);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_interior_load: 3 cases, 44 blocks, 0 mismatches");
  }
  return result;
}
