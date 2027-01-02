// SPDX-License-Identifier: Apache-2.0
// Isolated CPU-first fixture for pure-static __shared__ remote LOAD from
// interior remote ranks (0 < src_rank < size - 1, src_rank != rank) launched
// via cudaLaunchKernelEx with cudaLaunchAttributeClusterDimension and
// dynamicSmemBytes = 0 across the three frozen noncubic shapes
// (1x2x4, 4x2x1, 1x3x2).
// Separate from #846 (endpoint read-only), #859 (dynamic smem ring writes),
// and #866 (static endpoint writes): every block loads a 64-bit payload from
// a strictly interior remote rank while verifying exact local values,
// local-vs-remote address predicates, untouched neighboring static words,
// guarded host buffers, and an intentional --wrong-rank-control.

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

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kThreadsPerBlock = 32;
constexpr uint64_t kGuardSentinel = 0x51A71C10AD00BEEFULL;

__shared__ uint32_t g_static_buf[8];

#ifndef __CUDACC__
alignas(128) thread_local uint32_t g_backing_smem[2048];
void register_smem() { emu::shared_region(g_backing_smem, sizeof(g_backing_smem)); }
#endif

__host__ __device__ uint32_t linear_block_id(uint3 bidx, dim3 gdim) {
  return bidx.x + gdim.x * (bidx.y + gdim.y * bidx.z);
}

__host__ __device__ uint32_t linear_cluster_id(dim3 cidx, dim3 cgdim) {
  return cidx.x + cgdim.x * (cidx.y + cgdim.y * cidx.z);
}

__host__ __device__ uint32_t interior_source_rank(uint32_t rank, uint32_t size) {
  const uint32_t interior_count = size - 2u;
  return 1u + ((rank + 1u) % interior_count);
}

__host__ __device__ uint32_t make_payload_lo(uint32_t cluster_id, uint32_t rank) {
  return 0x19000000u ^ (cluster_id * 0x0105090Du) ^ (rank * 0x00002719u);
}

__host__ __device__ uint32_t make_payload_hi(uint32_t cluster_id, uint32_t rank) {
  return 0x91000000u ^ (cluster_id * 0x00070B11u) ^ (rank * 0x00004321u);
}

__host__ __device__ uint32_t make_neighbor_word(uint32_t block_id, uint32_t slot) {
  return 0x6E620000u ^ (block_id * 0x00010009u) ^ (slot * 0x000051A3u);
}

// Memory the kernel writes and the host reads in place: a vector on the emulator, managed memory on a GB10.
template <class T>
struct HostBuffer {
#ifdef __CUDACC__
  T* p = nullptr;
  HostBuffer(size_t count, T fill) {
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) {
      std::fprintf(stderr, "ERROR managed allocation failed\n");
      std::exit(2);
    }
    for (size_t i = 0; i < count; ++i) p[i] = fill;
  }
  ~HostBuffer() { cudaFree(p); }
  T* data() { return p; }
  T& operator[](size_t i) { return p[i]; }
#else
  std::vector<T> v;
  HostBuffer(size_t count, T fill) : v(count, fill) {}
  T* data() { return v.data(); }
  T& operator[](size_t i) { return v[i]; }
#endif
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;
};

// How many blocks reported: a std::atomic on the emulator, a managed word with atomicAdd on a GB10.
#ifdef __CUDACC__
using Callbacks = unsigned;
__device__ void count_callback(Callbacks* c) { atomicAdd(c, 1u); }
struct CallbackCounter {
  HostBuffer<unsigned> word{1, 0u};
  Callbacks* get() { return word.data(); }
  uint32_t count() { return word[0]; }
};
#else
using Callbacks = std::atomic<uint32_t>;
void count_callback(Callbacks* c) { c->fetch_add(1u, std::memory_order_relaxed); }
struct CallbackCounter {
  std::atomic<uint32_t> word{0};
  Callbacks* get() { return &word; }
  uint32_t count() { return word.load(std::memory_order_acquire); }
};
#endif

struct CaseSpec {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

struct BlockRecord {
  uint32_t cluster_id;
  uint32_t rank;
  uint32_t size;
  uint32_t src_rank;
  uint32_t local_lo;
  uint32_t local_hi;
  uint32_t remote_lo;
  uint32_t remote_hi;
  uint32_t local_pred_ok;
  uint32_t remote_pred_ok;
  uint32_t neighbors_ok;
};

struct LaunchState {
  BlockRecord* records;
  Callbacks* callbacks;
};

KERNEL void static_interior_load_kernel(LaunchState state) {
  const uint32_t tid = threadIdx.x;
  const uint32_t bid = linear_block_id(blockIdx, gridDim);
  const uint32_t cid = linear_cluster_id(__clusterIdx(), __clusterGridDimInClusters());
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();

  if (tid == 0) {
    g_static_buf[0] = make_neighbor_word(bid, 0);
    g_static_buf[1] = make_neighbor_word(bid, 1);
    g_static_buf[2] = make_payload_lo(cid, rank);
    g_static_buf[3] = make_payload_hi(cid, rank);
    g_static_buf[4] = make_neighbor_word(bid, 4);
    g_static_buf[5] = make_neighbor_word(bid, 5);
    g_static_buf[6] = make_neighbor_word(bid, 6);
    g_static_buf[7] = make_neighbor_word(bid, 7);
  }
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t src_rank = interior_source_rank(rank, size);
  uint32_t local_pred_ok = 1;
  uint32_t remote_pred_ok = 1;
  uint32_t remote_lo = 0;
  uint32_t remote_hi = 0;

  if (tid == 0) {
    auto* self_ptr = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_static_buf[2], rank));
    if (self_ptr != &g_static_buf[2]) local_pred_ok = 0;
    if (!__isCtaShared(self_ptr) || !__isClusterShared(self_ptr)) local_pred_ok = 0;
    if (__cluster_query_shared_rank(self_ptr) != rank) local_pred_ok = 0;

    if (src_rank == 0u || src_rank >= size - 1u || src_rank == rank) {
      remote_pred_ok = 0;
    }

    auto* src_lo = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_static_buf[2], src_rank));
    auto* src_hi = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_static_buf[3], src_rank));
    if (src_lo == &g_static_buf[2] || src_hi == &g_static_buf[3]) remote_pred_ok = 0;
    if (__isCtaShared(src_lo) || __isCtaShared(src_hi)) remote_pred_ok = 0;
    if (!__isClusterShared(src_lo) || !__isClusterShared(src_hi)) remote_pred_ok = 0;
    if (__cluster_query_shared_rank(src_lo) != src_rank) remote_pred_ok = 0;
    if (__cluster_query_shared_rank(src_hi) != src_rank) remote_pred_ok = 0;

    remote_lo = *src_lo;
    remote_hi = *src_hi;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (tid == 0) {
    uint32_t neighbors_ok = 1;
    const uint32_t neighbor_slots[6] = {0u, 1u, 4u, 5u, 6u, 7u};
    for (uint32_t s : neighbor_slots) {
      if (g_static_buf[s] != make_neighbor_word(bid, s)) {
        neighbors_ok = 0;
      }
    }

    state.records[bid] = BlockRecord{
        cid,
        rank,
        size,
        src_rank,
        g_static_buf[2],
        g_static_buf[3],
        remote_lo,
        remote_hi,
        local_pred_ok,
        remote_pred_ok,
        neighbors_ok,
    };
    count_callback(state.callbacks);
  }
}

bool capture = false;

// --capture: one line per block, the control flag, the case, the block, then every field of its record.
void print_records(const char* name, bool wrong_rank_control, const BlockRecord* records, uint32_t blocks) {
  for (uint32_t bid = 0; bid < blocks; ++bid) {
    const BlockRecord& r = records[bid];
    std::printf("BLOCK %s %s %u", wrong_rank_control ? "control" : "exact", name, bid);
    std::printf(" %08x", r.cluster_id);
    std::printf(" %08x", r.rank);
    std::printf(" %08x", r.size);
    std::printf(" %08x", r.src_rank);
    std::printf(" %08x", r.local_lo);
    std::printf(" %08x", r.local_hi);
    std::printf(" %08x", r.remote_lo);
    std::printf(" %08x", r.remote_hi);
    std::printf(" %08x", r.local_pred_ok);
    std::printf(" %08x", r.remote_pred_ok);
    std::printf(" %08x", r.neighbors_ok);
    std::putchar('\n');
  }
  std::fflush(stdout);
}

bool run_case(const CaseSpec& spec, bool wrong_rank_control) {
  const uint32_t total_blocks = spec.grid.x * spec.grid.y * spec.grid.z;
  const uint32_t cluster_size = spec.cluster.x * spec.cluster.y * spec.cluster.z;

  const size_t payload_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_bytes = sizeof(uint64_t) + payload_bytes + sizeof(uint64_t);
  HostBuffer<uint8_t> raw(total_bytes, 0);
  std::memcpy(raw.data(), &kGuardSentinel, sizeof(kGuardSentinel));
  std::memcpy(raw.data() + sizeof(uint64_t) + payload_bytes, &kGuardSentinel, sizeof(kGuardSentinel));
  auto* records = reinterpret_cast<BlockRecord*>(raw.data() + sizeof(uint64_t));

  CallbackCounter callbacks;

#ifndef __CUDACC__
  register_smem();
  emu::blocks_together(cluster_size, register_smem);
#endif

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = spec.cluster.x;
  attr.val.clusterDim.y = spec.cluster.y;
  attr.val.clusterDim.z = spec.cluster.z;

  const cudaLaunchConfig_t cfg = {
      spec.grid,
      dim3(kThreadsPerBlock, 1, 1),
      0,
      nullptr,
      &attr,
      1,
  };

  const int err = cudaLaunchKernelEx(&cfg, static_interior_load_kernel, LaunchState{records, callbacks.get()});
  if (err != static_cast<int>(cudaSuccess)) {
    std::fprintf(stderr, "FAIL %s: cudaLaunchKernelEx returned %d\n", spec.name, err);
    return false;
  }
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "FAIL %s: kernel failed\n", spec.name);
    return false;
  }
#endif
  if (capture) print_records(spec.name, wrong_rank_control, records, total_blocks);

  if (callbacks.count() != total_blocks) {
    std::fprintf(stderr, "FAIL %s: callbacks=%u expected=%u\n", spec.name,
                 callbacks.count(), total_blocks);
    return false;
  }

  uint64_t head_guard = 0;
  uint64_t tail_guard = 0;
  std::memcpy(&head_guard, raw.data(), sizeof(head_guard));
  std::memcpy(&tail_guard, raw.data() + sizeof(uint64_t) + payload_bytes, sizeof(tail_guard));
  if (head_guard != kGuardSentinel || tail_guard != kGuardSentinel) {
    std::fprintf(stderr, "FAIL %s: output buffer guard corrupted\n", spec.name);
    return false;
  }

  for (uint32_t bid = 0; bid < total_blocks; ++bid) {
    const BlockRecord& rec = records[bid];
    if (rec.size != cluster_size) {
      std::fprintf(stderr, "FAIL %s bid=%u: size=%u expected=%u\n", spec.name, bid, rec.size, cluster_size);
      return false;
    }
    if (!rec.local_pred_ok || !rec.remote_pred_ok || !rec.neighbors_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: pred/neighbor check failed (%u,%u,%u)\n",
                   spec.name, bid, rec.local_pred_ok, rec.remote_pred_ok, rec.neighbors_ok);
      return false;
    }

    const uint32_t want_local_lo = make_payload_lo(rec.cluster_id, rec.rank);
    const uint32_t want_local_hi = make_payload_hi(rec.cluster_id, rec.rank);
    if (rec.local_lo != want_local_lo || rec.local_hi != want_local_hi) {
      std::fprintf(stderr, "FAIL %s bid=%u: local=(0x%08x,0x%08x) expected=(0x%08x,0x%08x)\n",
                   spec.name, bid, rec.local_lo, rec.local_hi, want_local_lo, want_local_hi);
      return false;
    }

    const uint32_t expected_remote_rank = wrong_rank_control ? 0u : interior_source_rank(rec.rank, rec.size);
    const uint32_t want_remote_lo = make_payload_lo(rec.cluster_id, expected_remote_rank);
    const uint32_t want_remote_hi = make_payload_hi(rec.cluster_id, expected_remote_rank);
    if (rec.remote_lo != want_remote_lo || rec.remote_hi != want_remote_hi) {
      std::fprintf(stderr,
                   "FAIL %s bid=%u cid=%u rank=%u src=%u: remote=(0x%08x,0x%08x) expected=(0x%08x,0x%08x)\n",
                   spec.name, bid, rec.cluster_id, rec.rank, rec.src_rank,
                   rec.remote_lo, rec.remote_hi, want_remote_lo, want_remote_hi);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_rank_control = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (std::strcmp(argv[i], "--wrong-rank-control") == 0) {
      wrong_rank_control = true;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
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

  const CaseSpec cases[] = {
      {"noncubic_1x2x4_grid_2x2x4", dim3(2, 2, 4), dim3(1, 2, 4)},
      {"noncubic_4x2x1_grid_4x4x1", dim3(4, 4, 1), dim3(4, 2, 1)},
      {"noncubic_1x3x2_grid_2x3x2", dim3(2, 3, 2), dim3(1, 3, 2)},
  };

  int failed = 0;
  for (const CaseSpec& c : cases) {
    if (!run_case(c, wrong_rank_control)) {
      ++failed;
    }
  }
  if (failed != 0) {
    return 1;
  }
  std::printf("cluster_dsmem_static_interior_load: 3 cases, 44 blocks, 0 mismatches\n");
  return 0;
}
