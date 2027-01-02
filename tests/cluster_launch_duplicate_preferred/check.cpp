// SPDX-License-Identifier: Apache-2.0
// CPU-first fixture for extended cluster launches with a regular cluster shape
// and duplicate cudaLaunchAttributePreferredClusterDimension attributes,
// matching direct GB10 hardware semantics (CUDA 13.5, gpuq job 1212: last-wins).
// Checks single-preference control, same/conflicting duplicates in both orders,
// exact status/geometry/rank/DSMEM, exact callback counts, untouched guards,
// and a wrong first-wins control.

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

KERNEL void probe_kernel(BlockRecord* records, Callbacks* block_callbacks,
                  Callbacks* thread_callbacks, uint32_t salt) {
  count_callback(thread_callbacks);
  const uint32_t rank = __clusterRelativeBlockRank();
  const uint32_t size = __clusterSizeInBlocks();
  const dim3 cidx = __clusterIdx();
  const uint32_t my_tag = salt ^ (rank * 0x9E3779B1u) ^ (cidx.x * 0x85EBCA6Bu);

  if (threadIdx.x == 0) {
    count_callback(block_callbacks);
    g_peer_slot[0] = my_tag;
  }

  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  if (threadIdx.x == 0) {
    const uint32_t peer_rank = (rank + 1u) % size;
    const uint32_t* peer_ptr = static_cast<const uint32_t*>(__cluster_map_shared_rank(&g_peer_slot[0], peer_rank));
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
    rec.peer_tag = *peer_ptr;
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
    if (linear < 16u) state->output_words[linear] = 0xBAD0000000000000ULL | linear;
  }
}
#endif

std::vector<BlockRecord> run_accepted(const char* name, dim3 grid, dim3 regular, const std::vector<dim3>& prefs,
                                      dim3 expected_effective, uint32_t salt) {
  const uint32_t total_blocks = grid.x * grid.y * grid.z;
  const uint32_t eff_size = expected_effective.x * expected_effective.y * expected_effective.z;
  const size_t record_bytes = total_blocks * sizeof(BlockRecord);
  const size_t total_words = kGuardWords + (record_bytes / sizeof(uint64_t)) + kGuardWords;

  HostBuffer<uint64_t> buf(total_words, kUntouchedSlot);
  for (size_t i = 0; i < kGuardWords; ++i) {
    buf[i] = kGuardBefore ^ static_cast<uint64_t>(i);
    buf[total_words - kGuardWords + i] = kGuardAfter ^ static_cast<uint64_t>(i);
  }
  auto* records = reinterpret_cast<BlockRecord*>(buf.data() + kGuardWords);

  std::vector<cudaLaunchAttribute> attrs(1 + prefs.size());
  std::memset(attrs.data(), 0, attrs.size() * sizeof(cudaLaunchAttribute));
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {regular.x, regular.y, regular.z};
  for (size_t i = 0; i < prefs.size(); ++i) {
    attrs[1 + i].id = cudaLaunchAttributePreferredClusterDimension;
    attrs[1 + i].val.preferredClusterDim = {prefs[i].x, prefs[i].y, prefs[i].z};
  }

  CallbackCounter block_callbacks;
  CallbackCounter thread_callbacks;
#ifndef __CUDACC__
  emu::blocks_together(12, register_smem);
#endif
  const cudaLaunchConfig_t cfg = {grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs.data(),
                                  static_cast<unsigned int>(attrs.size())};
  const int rc = cudaLaunchKernelEx(&cfg, probe_kernel, records, block_callbacks.get(), thread_callbacks.get(), salt);
  if (rc != 0) fail(std::string("cudaLaunchKernelEx returned non-zero for ") + name);
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) fail("kernel failed");
#endif
  if (capture) print_records(records, total_blocks);

  const uint32_t got_blocks = block_callbacks.load(std::memory_order_acquire);
  const uint32_t got_threads = thread_callbacks.load(std::memory_order_acquire);
  if (got_blocks != total_blocks || got_threads != total_blocks * kThreadsPerBlock) {
    fail(std::string("callback count mismatch for ") + name + ": blocks=" + std::to_string(got_blocks) +
         ", threads=" + std::to_string(got_threads));
  }

  for (size_t i = 0; i < kGuardWords; ++i) {
    if (buf[i] != (kGuardBefore ^ static_cast<uint64_t>(i)) ||
        buf[total_words - kGuardWords + i] != (kGuardAfter ^ static_cast<uint64_t>(i))) {
      fail(std::string("guard corrupted for ") + name);
    }
  }

  std::vector<BlockRecord> out(records, records + total_blocks);
  for (uint32_t bx = 0; bx < grid.x; ++bx) {
    const BlockRecord& r = out[bx];
    const uint32_t exp_cidx = bx / expected_effective.x;
    const uint32_t exp_rank = bx % expected_effective.x;
    const uint32_t peer_rank = (exp_rank + 1u) % eff_size;
    const uint32_t exp_peer = salt ^ (peer_rank * 0x9E3779B1u) ^ (exp_cidx * 0x85EBCA6Bu);
    const bool ok = (r.specified == 1u) && (r.cdim_x == expected_effective.x) &&
                    (r.cdim_y == expected_effective.y) && (r.cdim_z == expected_effective.z) &&
                    (r.cidx_x == exp_cidx) && (r.cidx_y == 0u) && (r.cidx_z == 0u) && (r.rel_x == exp_rank) &&
                    (r.rel_y == 0u) && (r.rel_z == 0u) && (r.rank == exp_rank) && (r.size == eff_size) &&
                    (r.gdim_x == grid.x / expected_effective.x) && (r.gdim_y == 1u) && (r.gdim_z == 1u) &&
                    (r.peer_tag == exp_peer);
    if (!ok) {
      fail(std::string("geometry/DSMEM mismatch at block ") + std::to_string(bx) + " for " + name + ": got cdim.x=" +
           std::to_string(r.cdim_x) + ", expected " + std::to_string(expected_effective.x));
    }
  }
  return out;
}

#ifndef __CUDACC__
void run_refused(const char* name, dim3 grid, dim3 regular, const std::vector<dim3>& prefs, const char* expected_diag) {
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
    std::vector<cudaLaunchAttribute> attrs(1 + prefs.size());
    std::memset(attrs.data(), 0, attrs.size() * sizeof(cudaLaunchAttribute));
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {regular.x, regular.y, regular.z};
    for (size_t i = 0; i < prefs.size(); ++i) {
      attrs[1 + i].id = cudaLaunchAttributePreferredClusterDimension;
      attrs[1 + i].val.preferredClusterDim = {prefs[i].x, prefs[i].y, prefs[i].z};
    }
    emu::blocks_together(12, register_smem);
    const cudaLaunchConfig_t cfg = {grid, dim3(kThreadsPerBlock, 1, 1), 0, nullptr, attrs.data(),
                                    static_cast<unsigned int>(attrs.size())};
    cudaLaunchKernelEx(&cfg, refusal_probe_kernel, state);
    _exit(0);
  }

  close(pipefd[1]);
  std::string err_text;
  char chunk[256];
  ssize_t n = 0;
  while ((n = read(pipefd[0], chunk, sizeof chunk)) > 0) err_text.append(chunk, static_cast<size_t>(n));
  close(pipefd[0]);

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) fail("waitpid failed");
  const bool aborted = (!WIFEXITED(status)) || (WEXITSTATUS(status) != 0);
  if (!aborted) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("refused duplicate-preferred launch unexpectedly succeeded for ") + name);
  }
  if (err_text.find(expected_diag) == std::string::npos) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("missing diagnostic for ") + name + ": got '" + err_text + "'");
  }
  if (state->block_callbacks.load(std::memory_order_acquire) != 0u ||
      state->thread_callbacks.load(std::memory_order_acquire) != 0u) {
    munmap(mem, sizeof(SharedRefusalState));
    fail(std::string("refused launch leaked callbacks for ") + name);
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
  munmap(mem, sizeof(SharedRefusalState));
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool control = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) {
      capture = true;
    } else if (!control && std::strcmp(argv[i], "--wrong-first-wins-control") == 0) {
      control = true;
    } else {
      fail("usage: check [--capture] [--wrong-first-wins-control]");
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
    // Deliberately wrong control: assert first-wins (4x1x1) on [4x1x1, 8x1x1]; must fail non-zero.
    run_accepted("wrong_first_wins", dim3(8, 1, 1), dim3(2, 1, 1), {dim3(4, 1, 1), dim3(8, 1, 1)}, dim3(4, 1, 1),
                 0x51525354u);
    return 0;
  }
#endif

  constexpr uint32_t kSalt = 0x3579BDF1u;
  const auto single =
      run_accepted("single_pref4", dim3(8, 1, 1), dim3(2, 1, 1), {dim3(4, 1, 1)}, dim3(4, 1, 1), kSalt);
  const auto dup_same = run_accepted("dup_same_4_4", dim3(8, 1, 1), dim3(2, 1, 1), {dim3(4, 1, 1), dim3(4, 1, 1)},
                                     dim3(4, 1, 1), kSalt);
  if (std::memcmp(single.data(), dup_same.data(), single.size() * sizeof(BlockRecord)) != 0) {
    fail("dup_same_4_4 diverged from single_pref4 control");
  }

  run_accepted("dup_conflict_4_then_8", dim3(8, 1, 1), dim3(2, 1, 1), {dim3(4, 1, 1), dim3(8, 1, 1)}, dim3(8, 1, 1),
               kSalt);
  const auto dup_8_4 = run_accepted("dup_conflict_8_then_4", dim3(8, 1, 1), dim3(2, 1, 1),
                                    {dim3(8, 1, 1), dim3(4, 1, 1)}, dim3(4, 1, 1), kSalt);
  if (std::memcmp(single.data(), dup_8_4.data(), single.size() * sizeof(BlockRecord)) != 0) {
    fail("dup_conflict_8_then_4 diverged from single_pref4 control");
  }

  const auto dup_bad3_4 = run_accepted("dup_bad3_then_4", dim3(8, 1, 1), dim3(2, 1, 1),
                                       {dim3(3, 1, 1), dim3(4, 1, 1)}, dim3(4, 1, 1), kSalt);
  if (std::memcmp(single.data(), dup_bad3_4.data(), single.size() * sizeof(BlockRecord)) != 0) {
    fail("dup_bad3_then_4 diverged from single_pref4 control");
  }

  REFUSAL(run_refused("dup_4_then_bad3", dim3(8, 1, 1), dim3(2, 1, 1), {dim3(4, 1, 1), dim3(3, 1, 1)},
                      "the dimensions of a preferred cluster are not multiples of those of the cluster"));

  if (capture) {
    std::printf("cluster_launch_duplicate_preferred: the records of %u valid launches\n", launches);
    return 0;
  }
  std::printf("PASS: 5 accepted last-wins launches (incl. single-preference control), 1 last-wins refusal, exact callbacks and untouched guards\n");
  return 0;
}
