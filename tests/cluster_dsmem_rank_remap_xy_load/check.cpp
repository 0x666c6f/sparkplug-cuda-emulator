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

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using Words = std::array<uint32_t, 3>;
__shared__ uint32_t words[3];

struct Record {
  Words first;
  Words final;
  Words local;
  bool mapping_ok;
};

#ifndef __CUDACC__
alignas(128) thread_local uint32_t backing[2048];
void register_shared() {
  emu::shared_region(backing, sizeof(backing));
}
#endif

__host__ __device__ uint32_t initial_word(unsigned bid, unsigned slot) {
  // Payloads distinguish every block. The two guards distinguish the left
  // and right offsets and remain comparable when the control changes peer.
  return slot == 1 ? 0x81000000u | (bid << 12) | 0x35bu : 0x6a170000u | slot;
}

__host__ __device__ Words read_triplet(const uint32_t* payload) {
  return {payload[-1], payload[0], payload[1]};
}

KERNEL void load_kernel(Record* records, bool wrong_axis) {
  const unsigned bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const auto xyz = __clusterRelativeBlockIdx();
  if (threadIdx.x == 0) {
    for (unsigned slot = 0; slot < 3; ++slot) words[slot] = initial_word(bid, slot);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    auto& record = records[bid];
    record.mapping_ok = true;
    // Only the off-diagonal X/Y coordinates move under that transpose.
    if (xyz.x != xyz.y) {
      const unsigned peer_z = xyz.z ^ 1u;
      const unsigned first_rank = xyz.x + 2 * xyz.y + 4 * peer_z;
      const unsigned final_rank = wrong_axis ? peer_z + 2 * xyz.y + 4 * xyz.x
                                             : xyz.y + 2 * xyz.x + 4 * peer_z;
      auto* local = &words[1];
      auto* first = static_cast<uint32_t*>(__cluster_map_shared_rank(local, first_rank));
      auto* final = static_cast<uint32_t*>(__cluster_map_shared_rank(first, final_rank));

      record.mapping_ok = (wrong_axis || first != final) &&
                          __isClusterShared(first) && __isClusterShared(final) &&
                          !__isCtaShared(first) && !__isCtaShared(final) &&
                          __cluster_query_shared_rank(first) == first_rank &&
                          __cluster_query_shared_rank(final) == final_rank;
      if (record.mapping_ok) {
        record.first = read_triplet(first);
        record.final = read_triplet(final);
      }
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) records[bid].local = read_triplet(&words[1]);
}

bool capture = false;

// --capture: one line per block, the control flag, the shape, the block, whether the mapping held, the words.
void print_records(const char* shape, bool wrong_axis, const std::vector<Record>& records) {
  for (unsigned bid = 0; bid < records.size(); ++bid) {
    const Record& record = records[bid];
    std::printf("BLOCK %s %s %u %u", wrong_axis ? "control" : "exact", shape, bid, static_cast<unsigned>(record.mapping_ok));
    for (const auto* group : {&record.first, &record.final, &record.local}) {
      for (uint32_t word : *group) std::printf(" %08x", static_cast<unsigned>(word));
    }
    std::putchar('\n');
  }
}

struct Shape {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

Words expected_words(unsigned bid) {
  return {initial_word(bid, 0), initial_word(bid, 1), initial_word(bid, 2)};
}

int check(const Shape& shape, bool wrong_axis) {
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
  if (cudaLaunchKernelEx(&cfg, load_kernel, launch_records, wrong_axis) != cudaSuccess) {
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
  if (capture) print_records(shape.name, wrong_axis, records);

  // Explicit source ranks in X-major order. Diagonal readers are inactive.
  const unsigned inactive = 8;
  const unsigned intermediate[] = {inactive, 5, 6, inactive, inactive, 1, 2, inactive};
  const unsigned transposed[] = {inactive, 6, 5, inactive, inactive, 2, 1, inactive};
  const unsigned other_axis[] = {inactive, 5, 3, inactive, inactive, 4, 2, inactive};
  unsigned mismatches = 0;
  for (unsigned bid = 0; bid < blocks; ++bid) {
    const unsigned x = bid % g.x;
    const unsigned y = (bid / g.x) % g.y;
    const unsigned z = bid / (g.x * g.y);
    const unsigned rank = x % c.x + c.x * (y % c.y + c.y * (z % c.z));
    const auto peer_block = [&](unsigned peer) {
      const unsigned px = x - x % c.x + peer % c.x;
      const unsigned py = y - y % c.y + (peer / c.x) % c.y;
      const unsigned pz = z - z % c.z + peer / (c.x * c.y);
      return px + g.x * (py + g.y * pz);
    };
    const auto& record = records[bid];
    if (!record.mapping_ok || record.local != expected_words(bid)) {
      std::fprintf(stderr, "ERROR %s block %u: peer mapping or local check failed\n", shape.name, bid);
      return 2;
    }
    if (transposed[rank] == inactive) {
      if (record.first != Words{} || record.final != Words{}) {
        std::fprintf(stderr, "ERROR %s block %u: inactive reader produced remote words\n",
                     shape.name, bid);
        return 2;
      }
      continue;
    }
    const Words first = expected_words(peer_block(intermediate[rank]));
    const Words final = expected_words(peer_block(transposed[rank]));
    const Words alternate = expected_words(peer_block(other_axis[rank]));
    if (record.first != first || record.final[0] != final[0] ||
        record.final[2] != final[2] || (wrong_axis && record.final != alternate)) {
      std::fprintf(stderr, "ERROR %s block %u: peer or guard check failed\n", shape.name, bid);
      return 2;
    }
    if (record.final[1] != final[1]) ++mismatches;
  }
  if (mismatches != 0) {
    std::fprintf(stderr, "FAIL %s: %u final-peer payload words differ\n", shape.name, mismatches);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_axis = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!wrong_axis && std::strcmp(argv[i], "--wrong-axis-control") == 0) {
      wrong_axis = true;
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
      {"y-pair", dim3(2, 4, 2), dim3(2, 2, 2)},
      {"z-pair", dim3(2, 2, 4), dim3(2, 2, 2)},
  };
  int result = 0;
  for (const auto& shape : cases) {
    const int status = check(shape, wrong_axis);
    if (status > result) result = status;
  }
  if (result == 0) {
    std::puts("cluster_dsmem_rank_remap_xy_load: 16 final payloads, 16 intermediate payloads, "
              "64 remote guard words, 96 local words");
  }
  return result;
}
