// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture auditing __cluster_map_shared_rank at the first (0) and
// last (size - 1) valid ranks in noncubic clusters (1x2x4, 4x2x1, 1x3x2).
// Verifies exact queried rank, address identity/distinctness, round-trip mapping,
// __isClusterShared / __isCtaShared, independent local shared-memory control,
// out-of-bounds rank=size refusal, untouched guards, and a wrong-endpoint control.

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
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kGuardBefore = 0xDEADBEEFCAFEBABEULL;
constexpr uint64_t kGuardAfter = 0xA5A55A5AF00DBAADULL;
constexpr uint64_t kUntouchedSlot = 0x0F1E2D3C4B5A6978ULL;
constexpr size_t kGuardWords = 8;
constexpr uint32_t kThreadsPerBlock = 32;

__shared__ uint32_t g_endpoint_slot[4];
__shared__ uint32_t g_local_only[4];
#ifndef __CUDACC__
alignas(128) thread_local uint32_t g_smem[2048];
void register_smem() { emu::shared_region(g_smem, sizeof g_smem); }
#endif

struct EndpointRecord {
  uint32_t rank;
  uint32_t size;
  uint32_t first_queried_rank;
  uint32_t last_queried_rank;
  uint32_t first_val;
  uint32_t last_val;
  uint32_t local_sentinel_after;
  uint32_t flags;
};

static_assert(sizeof(EndpointRecord) == 8 * sizeof(uint32_t), "unexpected EndpointRecord size");

struct NoncubicCase {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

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

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::_Exit(1);
}

bool capture = false;

// --capture: one line per block, the control flag, the case, the block, then every field of its record.
void print_records(const char* name, bool inject_wrong_endpoint, const EndpointRecord* records, uint32_t blocks) {
  for (uint32_t bid = 0; bid < blocks; ++bid) {
    const EndpointRecord& r = records[bid];
    std::printf("BLOCK %s %s %u", inject_wrong_endpoint ? "control" : "exact", name, bid);
    std::printf(" %08x", r.rank);
    std::printf(" %08x", r.size);
    std::printf(" %08x", r.first_queried_rank);
    std::printf(" %08x", r.last_queried_rank);
    std::printf(" %08x", r.first_val);
    std::printf(" %08x", r.last_val);
    std::printf(" %08x", r.local_sentinel_after);
    std::printf(" %08x", r.flags);
    std::putchar('\n');
  }
  std::fflush(stdout);
}

KERNEL void endpoints_kernel(EndpointRecord* records, Callbacks* block_callbacks, uint32_t salt,
                      bool inject_wrong_endpoint) {
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();
  const dim3 cidx = __clusterIdx();
  const uint32_t cluster_id = cidx.x + __clusterGridDimInClusters().x *
                                           (cidx.y + __clusterGridDimInClusters().y * cidx.z);
  const uint32_t my_val = salt ^ (cluster_id * 0x85EBCA6Bu) ^ (rank * 0x9E3779B1u);
  const uint32_t my_local_sentinel = 0x5A000000u ^ (cluster_id << 8) ^ rank;

  if (threadIdx.x == 0) {
    count_callback(block_callbacks);
    g_endpoint_slot[0] = my_val;
    g_local_only[0] = my_local_sentinel;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    const uint32_t last_rank = size - 1u;
    uint32_t* const self_ptr = &g_endpoint_slot[0];
    uint32_t* const first_ptr = static_cast<uint32_t*>(__cluster_map_shared_rank(self_ptr, 0u));
    uint32_t* const last_ptr = static_cast<uint32_t*>(__cluster_map_shared_rank(self_ptr, last_rank));

    uint32_t flags = 0u;
    if (__isClusterShared(first_ptr)) flags |= (1u << 0);
    if (__isClusterShared(last_ptr)) flags |= (1u << 1);
    if (first_ptr != last_ptr) flags |= (1u << 2);
    if ((first_ptr == self_ptr) == (rank == 0u)) flags |= (1u << 3);
    if ((last_ptr == self_ptr) == (rank == last_rank)) flags |= (1u << 4);
    if (__cluster_map_shared_rank(first_ptr, rank) == self_ptr) flags |= (1u << 5);
    if (__cluster_map_shared_rank(last_ptr, rank) == self_ptr) flags |= (1u << 6);
    if (__isCtaShared(&g_local_only[0])) flags |= (1u << 7);
    if ((__isCtaShared(first_ptr) != 0u) == (rank == 0u)) flags |= (1u << 8);
    if ((__isCtaShared(last_ptr) != 0u) == (rank == last_rank)) flags |= (1u << 9);
    if (inject_wrong_endpoint && rank == last_rank && first_ptr != self_ptr) {
      flags &= ~(1u << 3);
    }

    const uint32_t linear_block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    EndpointRecord rec{};
    rec.rank = rank;
    rec.size = size;
    rec.first_queried_rank = __cluster_query_shared_rank(first_ptr);
    rec.last_queried_rank = __cluster_query_shared_rank(last_ptr);
    rec.first_val = *first_ptr;
    rec.last_val = *last_ptr;
    rec.local_sentinel_after = g_local_only[0];
    rec.flags = flags;
    records[linear_block] = rec;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

#ifndef __CUDACC__
// Only the emulator can refuse a rank past the cluster; on a GB10 it is undefined behavior.
void oob_rank_kernel() {
  if (threadIdx.x == 0) {
    const uint32_t size = __clusterSizeInBlocks();
    volatile void* p = __cluster_map_shared_rank(&g_endpoint_slot[0], size);
    (void)p;
  }
}

#endif

void run_noncubic_case(const NoncubicCase& c, uint32_t salt, bool inject_wrong_endpoint) {
  const uint32_t total_blocks = c.grid.x * c.grid.y * c.grid.z;
  const uint32_t csize = c.cluster.x * c.cluster.y * c.cluster.z;
  const size_t record_bytes = total_blocks * sizeof(EndpointRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  HostBuffer<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<EndpointRecord*>(buf.data() + kGuardWords);

  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {c.cluster.x, c.cluster.y, c.cluster.z};

  CallbackCounter block_callbacks;
#ifndef __CUDACC__
  emu::blocks_together(12, register_smem);
#endif
  const cudaLaunchConfig_t cfg = {c.grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, &attr, 1};
  const int rc = cudaLaunchKernelEx(&cfg, endpoints_kernel, records, block_callbacks.get(), salt, inject_wrong_endpoint);
  if (rc != 0) fail(std::string("cudaLaunchKernelEx failed for ") + c.name);
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) fail(std::string("kernel failed for ") + c.name);
#endif
  if (capture) print_records(c.name, inject_wrong_endpoint, records, total_blocks);
  if (block_callbacks.count() != total_blocks) {
    fail(std::string("callback count mismatch for ") + c.name);
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
        buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("guard corrupted for ") + c.name);
    }
  }

  const uint32_t cgx = c.grid.x / c.cluster.x;
  const uint32_t cgy = c.grid.y / c.cluster.y;
  constexpr uint32_t kAllFlags = (1u << 10) - 1u;
  for (uint32_t bz = 0; bz < c.grid.z; ++bz) {
    for (uint32_t by = 0; by < c.grid.y; ++by) {
      for (uint32_t bx = 0; bx < c.grid.x; ++bx) {
        const uint32_t linear = bx + c.grid.x * (by + c.grid.y * bz);
        const EndpointRecord& r = records[linear];
        const uint32_t cix = bx / c.cluster.x;
        const uint32_t ciy = by / c.cluster.y;
        const uint32_t ciz = bz / c.cluster.z;
        const uint32_t cid = cix + cgx * (ciy + cgy * ciz);
        const uint32_t rx = bx % c.cluster.x;
        const uint32_t ry = by % c.cluster.y;
        const uint32_t rz = bz % c.cluster.z;
        const uint32_t exp_rank = rx + c.cluster.x * (ry + c.cluster.y * rz);
        const uint32_t exp_first_val = salt ^ (cid * 0x85EBCA6Bu) ^ (0u * 0x9E3779B1u);
        const uint32_t exp_last_val = salt ^ (cid * 0x85EBCA6Bu) ^ ((csize - 1u) * 0x9E3779B1u);
        const uint32_t exp_local_sentinel = 0x5A000000u ^ (cid << 8) ^ exp_rank;

        const bool ok = (r.rank == exp_rank) && (r.size == csize) && (r.first_queried_rank == 0u) &&
                        (r.last_queried_rank == csize - 1u) && (r.first_val == exp_first_val) &&
                        (r.last_val == exp_last_val) && (r.local_sentinel_after == exp_local_sentinel) &&
                        (r.flags == kAllFlags);
        if (!ok) {
          fail(std::string("endpoint mapping mismatch at block ") + std::to_string(linear) + " for " + c.name +
               " flags=0x" + std::to_string(r.flags));
        }
      }
    }
  }
}

#ifndef __CUDACC__
void run_oob_refusal() {
  int pipefd[2];
  if (pipe(pipefd) != 0) fail("pipe failed");
  const pid_t pid = fork();
  if (pid < 0) fail("fork failed");
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {1, 2, 4};
    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {dim3(1, 2, 4), dim3(kThreadsPerBlock, 1, 1), 0, nullptr, &attr, 1};
    cudaLaunchKernelEx(&cfg, oob_rank_kernel);
    _exit(0);
  }
  close(pipefd[1]);
  std::string err;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], buf, sizeof buf)) > 0) err.append(buf, static_cast<size_t>(n));
  close(pipefd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) fail("waitpid failed");
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) fail("OOB rank=size unexpectedly succeeded");
  if (err.find("__cluster_map_shared_rank to a block that the cluster does not have") == std::string::npos) {
    fail(std::string("missing OOB diagnostic: ") + err);
  }
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool wrong_endpoint = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!wrong_endpoint && std::strcmp(argv[i], "--wrong-endpoint-control") == 0) {
      wrong_endpoint = true;
    } else {
      fail("usage: check [--capture] [--wrong-endpoint-control]");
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
  if (wrong_endpoint) {
    const NoncubicCase c = {"noncubic_1x2x4", dim3(2, 2, 4), dim3(1, 2, 4)};
    run_noncubic_case(c, 0x13572468u, true);
    return 0;
  }

  const NoncubicCase cases[] = {
      {"noncubic_1x2x4", dim3(2, 2, 4), dim3(1, 2, 4)},
      {"noncubic_4x2x1", dim3(4, 4, 1), dim3(4, 2, 1)},
      {"noncubic_1x3x2", dim3(2, 3, 2), dim3(1, 3, 2)},
  };
  uint32_t salt = 0x2468ACE0u;
  for (const auto& c : cases) {
    run_noncubic_case(c, salt, false);
    salt += 0x1020304u;
  }
#ifndef __CUDACC__
  // --capture prints what a GB10 prints too, so it leaves out the emulator-only refusal.
  if (!capture) {
    run_oob_refusal();
    std::printf("PASS: 3 noncubic endpoint rank-mapping shapes (first=0, last=size-1), local control & OOB refusal verified\n");
    return 0;
  }
#endif
  std::printf("PASS: 3 noncubic endpoint rank-mapping shapes (first=0, last=size-1) and local control verified\n");
  return 0;
}
