// SPDX-License-Identifier: Apache-2.0
// Standalone CPU fixture for a cluster peer reading distributed shared memory
// after an asynchronous copy (__pipeline_memcpy_async / __pipeline_commit /
// __pipeline_wait_prior). Establishes the defined reference with both copy
// completion and a cluster barrier across 4 portable layouts x 4 schedules,
// plus test-local fault controls for missing copy completion and missing
// cluster-barrier synchronization.
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "cuda_pipeline_primitives.h"
#include "launch_ex.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

// The rank a block reads: its next one. cluster_async_peer_installed_wrong_rank builds this file with 2, which the
// defined reference has to refuse in every launch.
#ifndef CLUSTER_ASYNC_PEER_HOP
#define CLUSTER_ASYNC_PEER_HOP 1u
#endif
constexpr uint32_t kLogicalBytes = 1024u;
// Per-block copied layout inside smem (all 16-byte aligned, strictly in-range [0, 64)):
//   [ 0.. 3] : 4-byte async copy
//   [ 8..15] : 8-byte async copy
//   [16..31] : 16-byte async copy
//   [32..47] : 16-byte async copy with zfill=4 (12 source bytes + 4 zero bytes)
constexpr uint32_t kRecordBytes = 48u;
constexpr uint32_t kRecordStride = 64u;

alignas(128) thread_local uint8_t smem[8192];
void region() { emu::shared_region(smem, sizeof smem); }

static inline uint32_t flat_block() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }

static inline uint8_t src_byte(uint32_t block, uint32_t off) {
  uint32_t x = 0x9e3779b9u ^ (block * 0x45d9f3bu) ^ (off * 0x119de1f3u);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  const uint8_t b = uint8_t(x & 0xffu);
  return b == 0xA5u ? uint8_t(0x5Au) : (b == 0x00u ? uint8_t(0x01u) : b);
}

// Mode 0: defined reference (copy completion + __syncthreads + cluster barrier)
// Mode 1: fault control omitting __pipeline_wait_prior(0) (in-flight cp.async across cluster barrier)
// Mode 2: fault control omitting the cluster barrier (peer reads before producer completes under adversarial schedule)
// Mode 3: as mode 1, and the producer never waits for the copy at all
__global__ void k_async_peer(const uint8_t* global_src, uint8_t* global_out, int mode) {
  const uint32_t b = flat_block();
  const uint8_t* const my_src = global_src + size_t(b) * kRecordStride;
  if (T == 0) {
    // Initialize local smem to sentinel 0x3C so an unsynchronized peer read sees stale bytes.
    std::memset(smem, 0x3C, kRecordBytes);
  }
  __syncthreads();
  if (mode == 2 && RANK == 0u) {
    // Delay producer rank 0 slightly so rank 1's unsynchronized read runs first under descending/interleaved orders.
    volatile uint32_t spin = 0u;
    for (uint32_t i = 0; i < 64u; ++i) spin += i;
    (void)spin;
  }
  if (T == 0) {
    __pipeline_memcpy_async(smem + 0u, my_src + 0u, 4u, 0u);
    __pipeline_memcpy_async(smem + 8u, my_src + 8u, 8u, 0u);
    __pipeline_memcpy_async(smem + 16u, my_src + 16u, 16u, 0u);
    __pipeline_memcpy_async(smem + 32u, my_src + 32u, 16u, 4u);
    __pipeline_commit();
    if (mode != 1 && mode != 3) __pipeline_wait_prior(0);
  }
  __syncthreads();
  if (mode != 2) META;

  if (T == 0) {
    const uint32_t peer = (RANK + CLUSTER_ASYNC_PEER_HOP) % SIZE;
    const uint8_t* const peer_smem = static_cast<const uint8_t*>(__cluster_map_shared_rank(smem, peer));
    uint8_t* const dst = global_out + size_t(b) * kRecordBytes;
    for (uint32_t i = 0; i < kRecordBytes; ++i) dst[i] = peer_smem[i];
  }
  if (mode == 1) {
    META;
    if (T == 0) __pipeline_wait_prior(0);  // drain only after all peers have read the in-flight bytes
  }
  META;
}

struct Layout {
  const char* label;
  dim3 grid;
  dim3 cluster;
};

struct Schedule {
  const char* label;
  const char* blocks;
  const char* warps;
};

uint32_t peer_block_id(dim3 grid, dim3 cluster, uint32_t b, uint32_t peer_rank) {
  const uint32_t bx = b % grid.x;
  const uint32_t by = (b / grid.x) % grid.y;
  const uint32_t bz = b / (grid.x * grid.y);
  const uint32_t c_ox = (bx / cluster.x) * cluster.x;
  const uint32_t c_oy = (by / cluster.y) * cluster.y;
  const uint32_t c_oz = (bz / cluster.z) * cluster.z;
  const uint32_t px = peer_rank % cluster.x;
  const uint32_t py = (peer_rank / cluster.x) % cluster.y;
  const uint32_t pz = peer_rank / (cluster.x * cluster.y);
  return (c_ox + px) + grid.x * ((c_oy + py) + grid.y * (c_oz + pz));
}

uint32_t rank_of(dim3 grid, dim3 cluster, uint32_t b) {
  const uint32_t bx = b % grid.x;
  const uint32_t by = (b / grid.x) % grid.y;
  const uint32_t bz = b / (grid.x * grid.y);
  return (bx % cluster.x) + cluster.x * ((by % cluster.y) + cluster.y * (bz % cluster.z));
}

std::vector<uint8_t> build_source(uint32_t blocks) {
  std::vector<uint8_t> src(size_t(blocks) * kRecordStride, 0u);
  for (uint32_t b = 0; b < blocks; ++b)
    for (uint32_t off = 0; off < kRecordBytes; ++off) src[size_t(b) * kRecordStride + off] = src_byte(b, off);
  return src;
}

std::vector<uint8_t> build_reference(const Layout& l, const std::vector<uint8_t>& src) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  const uint32_t csize = l.cluster.x * l.cluster.y * l.cluster.z;
  std::vector<uint8_t> want(size_t(blocks) * kRecordBytes, 0x3Cu);
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint32_t peer_r = (rank_of(l.grid, l.cluster, b) + 1u) % csize;
    const uint32_t peer_b = peer_block_id(l.grid, l.cluster, b, peer_r);
    uint8_t* const dst = want.data() + size_t(b) * kRecordBytes;
    const uint8_t* const psrc = src.data() + size_t(peer_b) * kRecordStride;
    std::memcpy(dst + 0u, psrc + 0u, 4u);    // 4-byte copy
    // [4..7] untouched sentinel 0x3C
    std::memcpy(dst + 8u, psrc + 8u, 8u);    // 8-byte copy
    std::memcpy(dst + 16u, psrc + 16u, 16u); // 16-byte copy
    std::memcpy(dst + 32u, psrc + 32u, 12u); // 16-byte copy with zfill=4 (12 source bytes)
    std::memset(dst + 44u, 0x00, 4u);        // 4 zero-filled bytes
  }
  return want;
}

std::vector<uint8_t> run_launch(const Layout& l, const Schedule& s, const std::vector<uint8_t>& src, int mode) {
  const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
  std::vector<uint8_t> out(size_t(blocks) * kRecordBytes, 0u);
  emu::blocks_together(12u, region);
  setenv("CUDA_EMU_BLOCK_ORDER", s.blocks, 1);
  setenv("CUDA_EMU_ORDER", s.warps, 1);
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {l.cluster.x, l.cluster.y, l.cluster.z};
  const cudaLaunchConfig_t cfg = {l.grid, dim3(32, 1, 1), kLogicalBytes, nullptr, &attr, 1};
  cudaLaunchKernelEx(&cfg, k_async_peer, src.data(), out.data(), mode);
  return out;
}

uint32_t count_byte_mismatches(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want) {
  uint32_t bad = 0u;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != want[i]) ++bad;
  return bad;
}

#ifdef CUDA_EMU_SHARED_RACES
// Runs one launch in a child, as the race check ends the process, and returns what it said ("" if the launch completed with the reference bytes).
std::string checked_launch(const Layout& l, const Schedule& s, int mode) {
  int fd[2];
  if (pipe(fd)) return "no pipe";
  std::fflush(nullptr);
  const pid_t child = fork();
  if (child < 0) return "no fork";
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0); // no crash report for each stop
    dup2(fd[1], 2);
    close(fd[0]);
    close(fd[1]);
    const auto src = build_source(l.grid.x * l.grid.y * l.grid.z);
    const uint32_t bad = count_byte_mismatches(run_launch(l, s, src, mode), build_reference(l, src));
    if (bad) std::fprintf(stderr, "completed with %u mismatched bytes", bad);
    std::fflush(nullptr);
    _exit(bad ? 1 : 0);
  }
  close(fd[1]);
  std::string said;
  char part[512];
  for (ssize_t n; (n = read(fd[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(fd[0]);
  int status = 0;
  waitpid(child, &status, 0);
  if (said.empty() && status) said = "ended without a message";
  return said;
}

// The same kernel under cuda_emulator::races: the defined reference is clean, and each missing synchronization is named.
int check_races(const Layout* layouts, const Schedule* schedules) {
  const char* const wanted[] = {"", "was of the destination of a cp.async in flight", "a data race in shared memory", "a thread ends with a cp.async it never waited for"};
  int failures = 0, launches = 0;
  for (int l = 0; l < 4; ++l)
    for (int s = 0; s < 4; ++s)
      for (int mode = 0; mode < 4; ++mode, ++launches) {
        const std::string said = checked_launch(layouts[l], schedules[s], mode);
        if (mode ? said.find(wanted[mode]) != std::string::npos : said.empty()) continue;
        ++failures;
        std::fprintf(stderr, "FAIL race check layout=%s schedule=%s mode=%d: \"%s\"\n", layouts[l].label, schedules[s].label, mode, said.c_str());
      }
  if (!failures) std::printf("cluster_async_peer_races PASS: %d launches, 16 clean and 48 stopped with the expected message\n", launches);
  return failures != 0;
}
#endif
}  // namespace

int main() {
  region();
  const Layout layouts[] = {
      {"2x1x1 (grid 4x1x1)", dim3(4, 1, 1), dim3(2, 1, 1)},
      {"4x1x1 (grid 8x1x1)", dim3(8, 1, 1), dim3(4, 1, 1)},
      {"2x2x1 (grid 4x2x1)", dim3(4, 2, 1), dim3(2, 2, 1)},
      {"2x2x2 (grid 2x2x2)", dim3(2, 2, 2), dim3(2, 2, 2)},
  };
  const Schedule schedules[] = {
      {"ascending/legacy", "ascending", "legacy"},
      {"descending/ascending", "descending", "ascending"},
      {"seeded:7/descending", "seeded:7", "descending"},
      {"seeded:11/interleaved:6", "seeded:11", "interleaved:6"},
  };

#ifdef CUDA_EMU_SHARED_RACES
  return check_races(layouts, schedules);
#endif
  uint32_t total_launches = 0u;
  uint32_t total_bytes = 0u;
  uint32_t failures = 0u;

  for (const Layout& l : layouts) {
    const uint32_t blocks = l.grid.x * l.grid.y * l.grid.z;
    const auto src = build_source(blocks);
    const auto want = build_reference(l, src);
    for (const Schedule& s : schedules) {
      const auto got = run_launch(l, s, src, 0);
      const uint32_t bad = count_byte_mismatches(got, want);
      ++total_launches;
      total_bytes += uint32_t(want.size());
      if (bad) {
        ++failures;
        std::fprintf(stderr, "FAIL defined reference layout=%s schedule=%s mismatches=%u\n", l.label, s.label, bad);
      }
    }
  }

  // Test-local fault control 1: missing __pipeline_wait_prior(0) before cluster barrier.
  // Emulator poisons in-flight cp.async destinations with 0xA5 until wait completes, so all 44 copied bytes per block mismatch.
  const Layout& ctrl_layout = layouts[0];  // 4 blocks, 2x1x1 clusters
  const auto ctrl_src = build_source(4u);
  const auto ctrl_want = build_reference(ctrl_layout, ctrl_src);
  const auto omit_wait_got = run_launch(ctrl_layout, schedules[0], ctrl_src, 1);
  const uint32_t omit_wait_bad = count_byte_mismatches(omit_wait_got, ctrl_want);
  if (omit_wait_bad != 4u * 44u) {
    ++failures;
    std::fprintf(stderr, "FAIL omit-wait control expected %u mismatched bytes, got %u\n", 4u * 44u, omit_wait_bad);
  }

  // Test-local fault control 2: missing cluster barrier between copy completion and peer read under descending block order.
  const auto omit_barrier_got = run_launch(ctrl_layout, schedules[1], ctrl_src, 2);
  const uint32_t omit_barrier_bad = count_byte_mismatches(omit_barrier_got, ctrl_want);
  if (omit_barrier_bad == 0u) {
    ++failures;
    std::fprintf(stderr, "FAIL omit-cluster-barrier control expected nonzero mismatches, got 0\n");
  }

  if (failures) return 1;
  std::printf("cluster_async_peer PASS: %u launches (%u bytes) across 4 layouts x 4 schedules match defined reference; fault controls caught (omit_wait=%u, omit_barrier=%u byte mismatches)\n",
              total_launches, total_bytes, omit_wait_bad, omit_barrier_bad);
  return 0;
}
