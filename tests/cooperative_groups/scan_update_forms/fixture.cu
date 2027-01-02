// SPDX-License-Identifier: Apache-2.0
// The eight inclusive_scan_update and exclusive_scan_update overloads of CUDA 13.5 (cuda::atomic& and
// const cuda::atomic_ref&, with an operator and with the default sum) over tiles of 32 and 8 and two coalesced groups,
// in the first warp of 64-thread blocks.
// libcu++ first: the emulator's gridDim and blockDim macros must not reach its runtime headers.
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 4, lanes = 32, groups = 7, lane_words = 11, final_words = 10;
constexpr unsigned total_words = blocks * lanes * lane_words + groups * final_words;
using Int = cuda::atomic<int, cuda::thread_scope_device>;
using Unsigned = cuda::atomic<unsigned, cuda::thread_scope_device>;

struct Destination {
  Int a1, a2;
  Unsigned a3, a4;
  alignas(8) long long r5, r6;
  unsigned r7, r8;

  __host__ __device__ Destination(unsigned g)
      : a1(-100 + static_cast<int>(g)), a2(7 * static_cast<int>(g)), a3(0x80000000u ^ g), a4(0xfffffff0u + g),
        r5((1ll << 40) ^ g), r6(-5), r7(0x5a5a0000u | g), r8(g) {}
};

// A signed minimum that is not cg::less, so the destination takes CUDA's compare-exchange loop.
struct SignedMinimum {
  __host__ __device__ long long operator()(long long a, long long b) const { return b < a ? b : a; }
};

__device__ unsigned first_group(unsigned block) { return block == 0 ? 0 : block == 1 ? 1 : block + 3; }

template <class G>
__device__ void sweep(const G& group, unsigned id, Destination* destinations, unsigned* row) {
  Destination& d = destinations[id];
  const unsigned rank = group.thread_rank(), b = blockIdx.x;
  const int v = static_cast<int>((rank * 2654435761u ^ b * 0x9e37u) % 1001u) - 500;
  const unsigned u = rank * 0x45d9f3bu ^ b << 20;
  const long long w = (static_cast<long long>(rank) - 13) * 0x1234567891ll ^ b;
  const cuda::atomic_ref<long long, cuda::thread_scope_device> r5(d.r5), r6(d.r6);
  const cuda::atomic_ref<unsigned, cuda::thread_scope_device> r7(d.r7), r8(d.r8);
  row[0] = rank | group.size() << 8 | id << 16;
  row[1] = static_cast<unsigned>(cg::inclusive_scan_update(group, d.a1, v, cg::plus<int>{}));
  row[2] = static_cast<unsigned>(cg::inclusive_scan_update(group, d.a2, v));
  row[3] = cg::exclusive_scan_update(group, d.a3, u, cg::greater<unsigned>{});
  row[4] = cg::exclusive_scan_update(group, d.a4, u);
  const long long s5 = cg::inclusive_scan_update(group, r5, w, SignedMinimum{});
  const long long s6 = cg::inclusive_scan_update(group, r6, w);
  row[5] = static_cast<unsigned>(s5), row[6] = static_cast<unsigned>(static_cast<unsigned long long>(s5) >> 32);
  row[7] = static_cast<unsigned>(s6), row[8] = static_cast<unsigned>(static_cast<unsigned long long>(s6) >> 32);
  row[9] = cg::exclusive_scan_update(group, r7, u, cg::bit_xor<unsigned>{});
  row[10] = cg::exclusive_scan_update(group, r8, u);
}

__global__ void forms(Destination* destinations, unsigned* out, bool early_read) {
  constexpr unsigned masks[] = {~0u, ~0u, 0xa5f00f5au, 0x80000001u};
  const auto block = cg::this_thread_block();
  const unsigned b = blockIdx.x, lane = threadIdx.x;
  // Block 1 scans in its second warp and reads in its first; the other blocks the other way round. So whichever warp
  // runs first, one block reads a destination before its update without the block sync.
  const bool scans = (lane >= lanes) == (b == 1);
  unsigned* row = out + (b * lanes + lane % lanes) * lane_words;
  const auto warp = cg::tiled_partition<32>(block);
  if (!scans) {
    // This warp only reads the results, below.
  } else if (b == 0) {
    sweep(warp, 0, destinations, row);
  } else if (b == 1) {
    const auto tile = cg::tiled_partition<8>(warp);
    sweep(tile, 1 + tile.meta_group_rank(), destinations, row);
  } else {
    if (masks[b] >> lane % lanes & 1u) {
#ifdef __CUDACC__
      __syncwarp(masks[b]);
#endif
      sweep(cg::coalesced_threads(), first_group(b), destinations, row);
    } else {
      for (unsigned i = 0; i < lane_words; ++i) row[i] = 0xdeadbeefu;
    }
  }
  // Threads of the other warp read the destinations of the block's groups, after the block meets.
  if (!early_read) block.sync();
  const unsigned count = b == 1 ? 4 : 1;
  if (!scans && lane % lanes < count) {
    const unsigned id = first_group(b) + lane % lanes;
    Destination& d = destinations[id];
    unsigned* fin = out + blocks * lanes * lane_words + id * final_words;
    fin[0] = static_cast<unsigned>(d.a1.load(cuda::memory_order_relaxed));
    fin[1] = static_cast<unsigned>(d.a2.load(cuda::memory_order_relaxed));
    fin[2] = d.a3.load(cuda::memory_order_relaxed);
    fin[3] = d.a4.load(cuda::memory_order_relaxed);
    const long long f5 = cuda::atomic_ref<long long, cuda::thread_scope_device>(d.r5).load(cuda::memory_order_relaxed);
    const long long f6 = cuda::atomic_ref<long long, cuda::thread_scope_device>(d.r6).load(cuda::memory_order_relaxed);
    fin[4] = static_cast<unsigned>(f5), fin[5] = static_cast<unsigned>(static_cast<unsigned long long>(f5) >> 32);
    fin[6] = static_cast<unsigned>(f6), fin[7] = static_cast<unsigned>(static_cast<unsigned long long>(f6) >> 32);
    fin[8] = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(d.r7).load(cuda::memory_order_relaxed);
    fin[9] = cuda::atomic_ref<unsigned, cuda::thread_scope_device>(d.r8).load(cuda::memory_order_relaxed);
  }
}

#ifdef __CUDACC__
__global__ void initialize(Destination* destinations) { new (&destinations[threadIdx.x]) Destination(threadIdx.x); }

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  // early-read: the CPU build alone, the destinations read without the block sync before it.
  const bool early_read = argc == 2 && !std::strcmp(argv[1], "early-read");
  if (argc > 2 || (argc == 2 && !early_read)) return 2;
  static unsigned out[total_words];
#ifdef __CUDACC__
  if (early_read) return 2;
  Destination* destinations;
  unsigned* device_out;
  check(cudaMalloc(&destinations, groups * sizeof(Destination)));
  check(cudaMalloc(&device_out, sizeof out));
  initialize<<<1, groups>>>(destinations);
  check(cudaGetLastError());
  forms<<<blocks, 2 * lanes>>>(destinations, device_out, false);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device_out, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_out));
  check(cudaFree(destinations));
#else
  alignas(Destination) static unsigned char storage[groups * sizeof(Destination)];
  Destination* destinations = reinterpret_cast<Destination*>(storage);
  for (unsigned g = 0; g < groups; ++g) new (&destinations[g]) Destination(g);
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, 2 * lanes, 0, [&] { forms(destinations, out, early_read); });
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
