// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture for extended cluster launches with explicit cluster dimension
// and scheduling policy in both attribute orders (dim-then-policy and policy-then-dim),
// checking cluster geometry, exact callback counts, peer DSMEM exchange, untouched
// memory guards, and incompatible-dimension / invalid-policy refusal controls.

// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator. A GB10
// build runs only the valid launches, with --capture: the emulator's refusals abort the process, so they stay here.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#define REFUSAL(call) \
  do {                \
    if (!capture) call; \
  } while (0)
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#define REFUSAL(call) \
  do {                \
  } while (0)
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kGuardBefore = 0xDEADBEEFCAFEBABEULL;
constexpr uint64_t kGuardAfter = 0xA5A55A5AF00DBAADULL;
constexpr uint64_t kUntouchedSlot = 0x0F1E2D3C4B5A6978ULL;
constexpr size_t kGuardWords = 8;
constexpr uint32_t kThreadsPerBlock = 32;

__shared__ uint32_t g_peer_slot[1];
#ifndef __CUDACC__
alignas(128) thread_local uint32_t g_smem[2048];
void register_smem() { emu::shared_region(g_smem, sizeof g_smem); }
#endif

struct BlockRecord {
  uint32_t specified;
  uint32_t cdim_x, cdim_y, cdim_z;
  uint32_t cidx_x, cidx_y, cidx_z;
  uint32_t rel_x, rel_y, rel_z;
  uint32_t rank;
  uint32_t size;
  uint32_t gdim_x, gdim_y, gdim_z;
  uint32_t peer_tag;
};

static_assert(sizeof(BlockRecord) == 16 * sizeof(uint32_t), "unexpected BlockRecord size");

struct SharedRefusalState {
  uint64_t guard_before[kGuardWords];
  std::atomic<uint32_t> block_callbacks;
  std::atomic<uint32_t> thread_callbacks;
  uint64_t output_words[16];
  uint64_t guard_after[kGuardWords];
};

struct GeometryCase {
  const char* name;
  dim3 grid;
  dim3 cluster;
};

enum class AttrOrder {
  DimThenPolicy,
  PolicyThenDim,
};

struct PolicyCase {
  const char* name;
  cudaClusterSchedulingPolicy policy;
};

bool capture = false;
unsigned launches = 0;  // --capture names each valid launch by its order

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

// Callback counts: a std::atomic on the emulator, a managed word with atomicAdd on a GB10.
#ifdef __CUDACC__
using Callbacks = unsigned;
__device__ void count_callback(Callbacks* c) { atomicAdd(c, 1u); }
struct CallbackCounter {
  HostBuffer<unsigned> word{1, 0u};
  Callbacks* get() { return word.data(); }
  uint32_t load(std::memory_order) { return word[0]; }
};
#else
using Callbacks = std::atomic<uint32_t>;
void count_callback(Callbacks* c) { c->fetch_add(1u, std::memory_order_relaxed); }
struct CallbackCounter {
  std::atomic<uint32_t> word{0};
  Callbacks* get() { return &word; }
  uint32_t load(std::memory_order order) { return word.load(order); }
};
#endif

void fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  std::_Exit(1);
}

void build_attrs(cudaLaunchAttribute attrs[2], dim3 cluster, cudaClusterSchedulingPolicy policy, AttrOrder order) {
  std::memset(attrs, 0, 2 * sizeof(cudaLaunchAttribute));
  const int dim_idx = (order == AttrOrder::DimThenPolicy) ? 0 : 1;
  const int pol_idx = 1 - dim_idx;
  attrs[dim_idx].id = cudaLaunchAttributeClusterDimension;
  attrs[dim_idx].val.clusterDim.x = cluster.x;
  attrs[dim_idx].val.clusterDim.y = cluster.y;
  attrs[dim_idx].val.clusterDim.z = cluster.z;
  attrs[pol_idx].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attrs[pol_idx].val.clusterSchedulingPolicyPreference = policy;
}

// --capture: one line per block of a valid launch, the launch, the block, then every field of its record.
void print_records(const BlockRecord* records, uint32_t blocks) {
  ++launches;
  for (uint32_t bid = 0; bid < blocks; ++bid) {
    const BlockRecord& r = records[bid];
    std::printf("BLOCK launch%u %u", launches, bid);
    for (uint32_t v : {r.specified, r.cdim_x, r.cdim_y, r.cdim_z, r.cidx_x, r.cidx_y, r.cidx_z, r.rel_x, r.rel_y, r.rel_z, r.rank, r.size, r.gdim_x, r.gdim_y, r.gdim_z, r.peer_tag}) std::printf(" %08x", v);
    std::putchar('\n');
  }
  std::fflush(stdout);
}

KERNEL void cluster_geometry_kernel(BlockRecord* records, Callbacks* block_callbacks,
                             Callbacks* thread_callbacks, uint32_t salt) {
  count_callback(thread_callbacks);

  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();
  const dim3 cidx = __clusterIdx();
  const uint32_t my_tag = salt ^ (rank * 0x9E3779B1u) ^ (cidx.x * 0x85EBCA6Bu) ^
                          (cidx.y * 0xC2B2AE35u) ^ (cidx.z * 0x27D4EB2Fu);

  if (threadIdx.x == 0) {
    count_callback(block_callbacks);
    g_peer_slot[0] = my_tag;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t peer_val = 0;
  if (threadIdx.x == 0) {
    const uint32_t peer_rank = (rank + 1u) % size;
    const uint32_t* peer_ptr = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_peer_slot[0], peer_rank));
    peer_val = *peer_ptr;

    const uint32_t linear_block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const dim3 cdim = __clusterDim();
    const dim3 rel = __clusterRelativeBlockIdx();
    const dim3 gdim = __clusterGridDimInClusters();

    BlockRecord rec{};
    rec.specified = __clusterDimIsSpecified() ? 1u : 0u;
    rec.cdim_x = cdim.x;
    rec.cdim_y = cdim.y;
    rec.cdim_z = cdim.z;
    rec.cidx_x = cidx.x;
    rec.cidx_y = cidx.y;
    rec.cidx_z = cidx.z;
    rec.rel_x = rel.x;
    rec.rel_y = rel.y;
    rec.rel_z = rel.z;
    rec.rank = rank;
    rec.size = size;
    rec.gdim_x = gdim.x;
    rec.gdim_y = gdim.y;
    rec.gdim_z = gdim.z;
    rec.peer_tag = peer_val;
    records[linear_block] = rec;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

#ifndef __CUDACC__
void refusal_probe_kernel(SharedRefusalState* state) {
  state->thread_callbacks.fetch_add(1u, std::memory_order_relaxed);
  if (threadIdx.x == 0) {
    state->block_callbacks.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t linear = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    if (linear < 16u) {
      state->output_words[linear] = 0xBAD0000000000000ULL | linear;
    }
  }
}
#endif

std::vector<BlockRecord> run_valid_case(const GeometryCase& geom, const PolicyCase& pol, AttrOrder order,
                                        uint32_t salt) {
  const uint32_t total_blocks = geom.grid.x * geom.grid.y * geom.grid.z;
  const uint32_t cluster_blocks = geom.cluster.x * geom.cluster.y * geom.cluster.z;
  const size_t record_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  HostBuffer<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<BlockRecord*>(buf.data() + kGuardWords);

  CallbackCounter block_callbacks;
  CallbackCounter thread_callbacks;

  cudaLaunchAttribute attrs[2];
  build_attrs(attrs, geom.cluster, pol.policy, order);

#ifndef __CUDACC__
  emu::blocks_together(12, register_smem);
#endif
  const cudaLaunchConfig_t cfg = {geom.grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};

  const int rc = cudaLaunchKernelEx(&cfg, cluster_geometry_kernel, records, block_callbacks.get(), thread_callbacks.get(), salt);
  if (rc != 0) {
    fail(std::string("cudaLaunchKernelEx returned non-zero for ") + geom.name + " / " + pol.name);
  }
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) fail("kernel failed");
#endif
  if (capture) print_records(records, total_blocks);

  const uint32_t got_blocks = block_callbacks.load(std::memory_order_acquire);
  const uint32_t got_threads = thread_callbacks.load(std::memory_order_acquire);
  if (got_blocks != total_blocks) {
    fail(std::string("block callback count mismatch for ") + geom.name + ": got " + std::to_string(got_blocks) +
         ", expected " + std::to_string(total_blocks));
  }
  if (got_threads != total_blocks * kThreadsPerBlock) {
    fail(std::string("thread callback count mismatch for ") + geom.name + ": got " + std::to_string(got_threads) +
         ", expected " + std::to_string(total_blocks * kThreadsPerBlock));
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i))) {
      fail(std::string("leading guard corrupted at word ") + std::to_string(i) + " for " + geom.name);
    }
    if (buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("trailing guard corrupted at word ") + std::to_string(i) + " for " + geom.name);
    }
  }

  std::vector<BlockRecord> out(records, records + total_blocks);
  for (uint32_t bz = 0; bz < geom.grid.z; ++bz) {
    for (uint32_t by = 0; by < geom.grid.y; ++by) {
      for (uint32_t bx = 0; bx < geom.grid.x; ++bx) {
        const uint32_t linear = bx + geom.grid.x * (by + geom.grid.y * bz);
        const BlockRecord& r = out[linear];
        const uint32_t exp_cidx_x = bx / geom.cluster.x;
        const uint32_t exp_cidx_y = by / geom.cluster.y;
        const uint32_t exp_cidx_z = bz / geom.cluster.z;
        const uint32_t exp_rel_x = bx % geom.cluster.x;
        const uint32_t exp_rel_y = by % geom.cluster.y;
        const uint32_t exp_rel_z = bz % geom.cluster.z;
        const uint32_t exp_rank = exp_rel_x + geom.cluster.x * (exp_rel_y + geom.cluster.y * exp_rel_z);
        const uint32_t peer_rank = (exp_rank + 1u) % cluster_blocks;
        const uint32_t exp_peer_tag = salt ^ (peer_rank * 0x9E3779B1u) ^ (exp_cidx_x * 0x85EBCA6Bu) ^
                                      (exp_cidx_y * 0xC2B2AE35u) ^ (exp_cidx_z * 0x27D4EB2Fu);

        const bool ok = (r.specified == 1u) && (r.cdim_x == geom.cluster.x) && (r.cdim_y == geom.cluster.y) &&
                        (r.cdim_z == geom.cluster.z) && (r.cidx_x == exp_cidx_x) && (r.cidx_y == exp_cidx_y) &&
                        (r.cidx_z == exp_cidx_z) && (r.rel_x == exp_rel_x) && (r.rel_y == exp_rel_y) &&
                        (r.rel_z == exp_rel_z) && (r.rank == exp_rank) && (r.size == cluster_blocks) &&
                        (r.gdim_x == geom.grid.x / geom.cluster.x) && (r.gdim_y == geom.grid.y / geom.cluster.y) &&
                        (r.gdim_z == geom.grid.z / geom.cluster.z) && (r.peer_tag == exp_peer_tag);
        if (!ok) {
          fail(std::string("geometry/DSMEM mismatch at block ") + std::to_string(linear) + " for " + geom.name +
               " / " + pol.name);
        }
      }
    }
  }
  return out;
}

#ifndef __CUDACC__
void run_refusal_case(const char* name, dim3 grid, dim3 cluster, cudaClusterSchedulingPolicy policy, AttrOrder order,
                      const char* expected_diag, bool expect_abort) {
  void* mem = mmap(nullptr, sizeof(SharedRefusalState), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) fail("mmap failed");
  auto* state = new (mem) SharedRefusalState{};
  for (size_t i = 0; i < kGuardWords; ++i) {
    state->guard_before[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    state->guard_after[i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  state->block_callbacks.store(0u, std::memory_order_relaxed);
  state->thread_callbacks.store(0u, std::memory_order_relaxed);
  for (uint64_t& w : state->output_words) w = kUntouchedSlot;

  int pipefd[2];
  if (pipe(pipefd) != 0) fail("pipe failed");

  const pid_t pid = fork();
  if (pid < 0) fail("fork failed");
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);

    cudaLaunchAttribute attrs[2];
    build_attrs(attrs, cluster, policy, order);
    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs, 2};
    cudaLaunchKernelEx(&cfg, refusal_probe_kernel, state);
    _exit(0);
  }

  close(pipefd[1]);
  std::string err_text;
  char chunk[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], chunk, sizeof chunk)) > 0) {
    err_text.append(chunk, static_cast<size_t>(n));
  }
  close(pipefd[0]);

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) fail("waitpid failed");

  const bool aborted = (!WIFEXITED(status)) || (WEXITSTATUS(status) != 0);
  if (aborted != expect_abort) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("refusal outcome mismatch for ") + name + ": aborted=" + (aborted ? "true" : "false") +
         ", expected=" + (expect_abort ? "true" : "false") + ", stderr=" + err_text);
  }

  if (expect_abort) {
    if (expected_diag && err_text.find(expected_diag) == std::string::npos) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("missing diagnostic for ") + name + ": expected '" + expected_diag + "', got '" + err_text +
           "'");
    }
    const uint32_t bc = state->block_callbacks.load(std::memory_order_acquire);
    const uint32_t tc = state->thread_callbacks.load(std::memory_order_acquire);
    if (bc != 0u || tc != 0u) {
      munmap(mem, sizeof(SharedRefusalState));
      fail(std::string("refused launch leaked callbacks for ") + name + ": blocks=" + std::to_string(bc) +
           ", threads=" + std::to_string(tc));
    }
    for (size_t i = 0; i < kGuardWords; ++i) {
      if (state->guard_before[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
          state->guard_after[i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
        munmap(mem, sizeof(SharedRefusalState));
        fail(std::string("refused launch corrupted guard for ") + name);
      }
    }
    for (size_t i = 0; i < 16; ++i) {
      if (state->output_words[i] != kUntouchedSlot) {
        munmap(mem, sizeof(SharedRefusalState));
        fail(std::string("refused launch touched output slot for ") + name);
      }
    }
  }

  munmap(mem, sizeof(SharedRefusalState));
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool control = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!control && std::strcmp(argv[i], "--wrong-control") == 0) {
      control = true;
    } else {
      fail("usage: check [--capture] [--wrong-control]");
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
  if (!capture || control) fail("a GB10 build runs --capture only");
#endif
#ifndef __CUDACC__
  if (control) {
    // Deliberately wrong control: expect an incompatible-dimension launch (grid=3x2x1, cluster=2x1x1)
    // in policy-then-dim order to succeed; must fail non-zero.
    run_refusal_case("wrong-control incompatible dim (policy-then-dim)", dim3(3, 2, 1), dim3(2, 1, 1),
                     cudaClusterSchedulingPolicyLoadBalancing, AttrOrder::PolicyThenDim, nullptr, false);
    return 0;
  }
#endif

  const GeometryCase geoms[] = {
      {"grid4x2x1_cluster2x2x1", dim3(4, 2, 1), dim3(2, 2, 1)},
      {"grid2x2x2_cluster2x1x2", dim3(2, 2, 2), dim3(2, 1, 2)},
      {"grid3x2x2_cluster1x2x2", dim3(3, 2, 2), dim3(1, 2, 2)},
  };
  const PolicyCase policies[] = {
      {"Default", cudaClusterSchedulingPolicyDefault},
      {"Spread", cudaClusterSchedulingPolicySpread},
      {"LoadBalancing", cudaClusterSchedulingPolicyLoadBalancing},
  };

  uint32_t valid_launches = 0;
  uint32_t salt = 0x13572468u;
  for (const auto& geom : geoms) {
    for (const auto& pol : policies) {
      const auto forward = run_valid_case(geom, pol, AttrOrder::DimThenPolicy, salt);
      const auto reversed = run_valid_case(geom, pol, AttrOrder::PolicyThenDim, salt);
      if (forward.size() != reversed.size() ||
          std::memcmp(forward.data(), reversed.data(), forward.size() * sizeof(BlockRecord)) != 0) {
        fail(std::string("attribute-order output divergence for ") + geom.name + " / " + pol.name);
      }
      valid_launches += 2;
      salt += 0x1020304u;
    }
  }

  uint32_t refusal_controls = 0;
  for (AttrOrder order : {AttrOrder::DimThenPolicy, AttrOrder::PolicyThenDim}) {
    const char* tag = (order == AttrOrder::DimThenPolicy) ? "dim-then-policy" : "policy-then-dim";
    REFUSAL(run_refusal_case((std::string("non-divisible 3x2x1 by 2x1x1 (") + tag + ")").c_str(), dim3(3, 2, 1),
                             dim3(2, 1, 1), cudaClusterSchedulingPolicyLoadBalancing, order,
                             "the dimensions of a cluster do not divide those of the grid", true));
    REFUSAL(run_refusal_case((std::string("zero cluster dim 0x1x1 (") + tag + ")").c_str(), dim3(2, 2, 1), dim3(0, 1, 1),
                             cudaClusterSchedulingPolicySpread, order, "cluster", true));
    REFUSAL(run_refusal_case((std::string("non-portable 9x1x1 without opt-in (") + tag + ")").c_str(), dim3(9, 1, 1),
                             dim3(9, 1, 1), cudaClusterSchedulingPolicyDefault, order,
                             "a larger cluster than the 8 blocks of a portable one", true));
    REFUSAL(run_refusal_case((std::string("unsupported policy RubinDsmemLocality (") + tag + ")").c_str(), dim3(2, 1, 1),
                             dim3(2, 1, 1), cudaClusterSchedulingPolicyRubinDsmemLocality, order,
                             "a cluster scheduling policy the emulator does not have", true));
    refusal_controls += 4;
  }

  if (capture) {
    std::printf("cluster_launch_attribute_order: the records of %u valid launches\n", launches);
    return 0;
  }
  std::printf("PASS: %u valid reversed-order launches, %u refusal controls, exact callbacks and untouched guards\n",
              valid_launches, refusal_controls);
  return 0;
}
