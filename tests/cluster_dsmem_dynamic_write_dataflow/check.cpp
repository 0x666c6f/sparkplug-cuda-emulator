// SPDX-License-Identifier: Apache-2.0
// Isolated CPU-first fixture for cross-rank dynamic shared-memory (DSMEM)
// remote-WRITE / local-READ ring dataflow launched via cudaLaunchKernelEx
// with cudaLaunchAttributeClusterDimension and dynamicSmemBytes > 0.
// Separate from static read-only rank-mapping endpoint fixtures (#846):
// every block writes a cluster-and-rank-unique 64-bit payload into peer
// (rank + 1) % size's dynamic shared memory, synchronizes at a cluster
// barrier, and locally reads back the payload from (rank + size - 1) % size
// while verifying adjacent dynamic-smem guards, an independent static
// __shared__ local control, and output-buffer sentinel guards stay untouched.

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
constexpr size_t kDynamicSmemBytes = 256;
constexpr uint64_t kGuardSentinel = 0xD15EA5E5C0FFEE42ULL;
constexpr uint32_t kInboxInitLo = 0xBAD0F00Du;
constexpr uint32_t kInboxInitHi = 0xFEEDFACEu;

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t g_dyn_smem[];
#else
alignas(128) thread_local uint32_t g_dyn_smem[2048];
#endif
__shared__ uint32_t g_static_local_ctrl[4];

#ifndef __CUDACC__
void register_dyn_smem() { emu::shared_region(g_dyn_smem, sizeof(g_dyn_smem)); }
#endif

__host__ __device__ uint32_t linear_block_id(uint3 bidx, dim3 gdim) {
  return bidx.x + gdim.x * (bidx.y + gdim.y * bidx.z);
}

__host__ __device__ uint32_t linear_cluster_id(dim3 cidx, dim3 cgdim) {
  return cidx.x + cgdim.x * (cidx.y + cgdim.y * cidx.z);
}

__host__ __device__ uint32_t make_tag_lo(uint32_t cluster_id, uint32_t src_rank) {
  return 0xA1000000u ^ (cluster_id * 0x01010001u) ^ (src_rank * 0x00001357u);
}

__host__ __device__ uint32_t make_tag_hi(uint32_t cluster_id, uint32_t src_rank) {
  return 0x5E000000u ^ (cluster_id * 0x00030507u) ^ (src_rank * 0x00002468u);
}

__host__ __device__ uint32_t make_guard_word(uint32_t block_id, uint32_t slot) {
  return 0xC0DE0000u ^ (block_id * 0x10003u) ^ (slot * 0x9E37u);
}

__host__ __device__ uint32_t make_static_ctrl(uint32_t block_id, uint32_t slot) {
  return 0x57A70000u ^ (block_id * 0x20005u) ^ (slot * 0x41C6u);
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
  uint32_t recv_lo;
  uint32_t recv_hi;
  uint32_t dyn_guards_ok;
  uint32_t static_ctrl_ok;
  uint32_t query_ok;
};

struct LaunchState {
  BlockRecord* records;
  Callbacks* callbacks;
};

KERNEL void ring_write_kernel(LaunchState state) {
  const uint32_t tid = threadIdx.x;
  const uint32_t bid = linear_block_id(blockIdx, gridDim);
  const uint32_t cid = linear_cluster_id(__clusterIdx(), __clusterGridDimInClusters());
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();

  if (tid == 0) {
    // Initialize dynamic smem guard words surrounding the inbox [2..3].
    g_dyn_smem[0] = make_guard_word(bid, 0);
    g_dyn_smem[1] = make_guard_word(bid, 1);
    g_dyn_smem[2] = kInboxInitLo;
    g_dyn_smem[3] = kInboxInitHi;
    g_dyn_smem[4] = make_guard_word(bid, 4);
    g_dyn_smem[5] = make_guard_word(bid, 5);

    // Initialize independent static __shared__ local control.
    for (uint32_t i = 0; i < 4; ++i) {
      g_static_local_ctrl[i] = make_static_ctrl(bid, i);
    }
  }
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t query_ok = 1;
  if (tid == 0) {
    const uint32_t dst_rank = (rank + 1u) % size;
    auto* dst_lo = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_dyn_smem[2], dst_rank));
    auto* dst_hi = static_cast<uint32_t*>(__cluster_map_shared_rank(&g_dyn_smem[3], dst_rank));

    if (!__isClusterShared(dst_lo) || !__isClusterShared(dst_hi)) query_ok = 0;
    if (__cluster_query_shared_rank(dst_lo) != dst_rank) query_ok = 0;
    if (__cluster_query_shared_rank(dst_hi) != dst_rank) query_ok = 0;

    *dst_lo = make_tag_lo(cid, rank);
    *dst_hi = make_tag_hi(cid, rank);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (tid == 0) {
    uint32_t dyn_guards_ok = 1;
    if (g_dyn_smem[0] != make_guard_word(bid, 0)) dyn_guards_ok = 0;
    if (g_dyn_smem[1] != make_guard_word(bid, 1)) dyn_guards_ok = 0;
    if (g_dyn_smem[4] != make_guard_word(bid, 4)) dyn_guards_ok = 0;
    if (g_dyn_smem[5] != make_guard_word(bid, 5)) dyn_guards_ok = 0;

    uint32_t static_ctrl_ok = 1;
    for (uint32_t i = 0; i < 4; ++i) {
      if (g_static_local_ctrl[i] != make_static_ctrl(bid, i)) static_ctrl_ok = 0;
    }

    state.records[bid] = BlockRecord{
        cid,
        rank,
        size,
        g_dyn_smem[2],
        g_dyn_smem[3],
        dyn_guards_ok,
        static_ctrl_ok,
        query_ok,
    };
    count_callback(state.callbacks);
  }
}

bool capture = false;

// --capture: one line per block, the control flag, the case, the block, then every field of its record.
void print_records(const char* name, bool wrong_control, const BlockRecord* records, uint32_t blocks) {
  for (uint32_t bid = 0; bid < blocks; ++bid) {
    const BlockRecord& r = records[bid];
    std::printf("BLOCK %s %s %u", wrong_control ? "control" : "exact", name, bid);
    std::printf(" %08x", r.cluster_id);
    std::printf(" %08x", r.rank);
    std::printf(" %08x", r.size);
    std::printf(" %08x", r.recv_lo);
    std::printf(" %08x", r.recv_hi);
    std::printf(" %08x", r.dyn_guards_ok);
    std::printf(" %08x", r.static_ctrl_ok);
    std::printf(" %08x", r.query_ok);
    std::putchar('\n');
  }
  std::fflush(stdout);
}

bool run_case(const CaseSpec& spec, bool wrong_control) {
  const uint32_t total_blocks = spec.grid.x * spec.grid.y * spec.grid.z;
  const uint32_t cluster_size = spec.cluster.x * spec.cluster.y * spec.cluster.z;

  // Guarded host buffer: leading 64-bit guard + BlockRecords + trailing 64-bit guard.
  const size_t payload_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_bytes = sizeof(uint64_t) + payload_bytes + sizeof(uint64_t);
  HostBuffer<uint8_t> raw(total_bytes, 0);
  std::memcpy(raw.data(), &kGuardSentinel, sizeof(kGuardSentinel));
  std::memcpy(raw.data() + sizeof(uint64_t) + payload_bytes, &kGuardSentinel, sizeof(kGuardSentinel));
  auto* records = reinterpret_cast<BlockRecord*>(raw.data() + sizeof(uint64_t));

  CallbackCounter callbacks;

#ifndef __CUDACC__
  register_dyn_smem();
  emu::blocks_together(cluster_size, register_dyn_smem);
#endif

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = spec.cluster.x;
  attr.val.clusterDim.y = spec.cluster.y;
  attr.val.clusterDim.z = spec.cluster.z;

  const cudaLaunchConfig_t cfg = {
      spec.grid,
      dim3(kThreadsPerBlock, 1, 1),
      kDynamicSmemBytes,
      nullptr,
      &attr,
      1,
  };

  const int err = cudaLaunchKernelEx(&cfg, ring_write_kernel, LaunchState{records, callbacks.get()});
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
  if (capture) print_records(spec.name, wrong_control, records, total_blocks);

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
    if (!rec.query_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: __isClusterShared/__cluster_query_shared_rank mismatch\n", spec.name, bid);
      return false;
    }
    if (!rec.dyn_guards_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: adjacent dynamic smem guard corrupted\n", spec.name, bid);
      return false;
    }
    if (!rec.static_ctrl_ok) {
      std::fprintf(stderr, "FAIL %s bid=%u: independent static __shared__ local control corrupted\n", spec.name, bid);
      return false;
    }

    const uint32_t expected_src =
        wrong_control ? ((rec.rank + 1u) % rec.size) : ((rec.rank + rec.size - 1u) % rec.size);
    const uint32_t want_lo = make_tag_lo(rec.cluster_id, expected_src);
    const uint32_t want_hi = make_tag_hi(rec.cluster_id, expected_src);
    if (rec.recv_lo != want_lo || rec.recv_hi != want_hi) {
      std::fprintf(stderr,
                   "FAIL %s bid=%u cid=%u rank=%u: recv=(0x%08x,0x%08x) expected=(0x%08x,0x%08x)\n",
                   spec.name, bid, rec.cluster_id, rec.rank, rec.recv_lo, rec.recv_hi, want_lo, want_hi);
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_control = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (std::strcmp(argv[i], "--wrong-dataflow-control") == 0) {
      wrong_control = true;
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
    if (!run_case(c, wrong_control)) {
      ++failed;
    }
  }

  if (failed != 0) {
    return 1;
  }
  std::printf("cluster_dsmem_dynamic_write_dataflow: 3 cases, 44 blocks, 0 mismatches\n");
  return 0;
}
