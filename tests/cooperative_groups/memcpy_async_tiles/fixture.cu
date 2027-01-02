// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;

template <std::size_t N>
struct aligned {
  std::size_t value;
  __host__ __device__ constexpr operator std::size_t() const { return value; }
};

// Each group copies into its own 128-byte slot. Counts in bytes; hint 16
// uses whole 16-byte segments, so the tile path repeats the last segment on
// lanes past the remainder, as CUDA does.
__device__ constexpr unsigned counts[] = {0, 16, 48, 80, 112, 37, 100};
constexpr unsigned ncounts = 7, threads = 64, slot = 128, slots = 64, modes = 6;
constexpr unsigned per_case = slots * slot;

struct Buffers {
  alignas(16) unsigned char src[slots * slot + 64];
  unsigned char out[modes * ncounts * per_case];
};

template <class G>
__device__ void copy_one(const G& g, unsigned group, unsigned c, unsigned char* sh, const unsigned char* src) {
  unsigned char* dst = sh + group * slot;
  const unsigned char* from = src + group * slot + 16;
  if (c % 2) cg::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(from), aligned<16>{counts[c]});
  else cg::memcpy_async(g, static_cast<void*>(dst + 2), static_cast<const void*>(from + 4), std::size_t(counts[c]));
  cg::wait(g);
}

__global__ void sweep(Buffers* buf) {
  alignas(16) __shared__ unsigned char sh[slots * slot];
  const auto block = cg::this_thread_block();
  const unsigned t = threadIdx.x;
  for (unsigned m = 0; m < modes; ++m) {
    for (unsigned c = 0; c < ncounts; ++c) {
      for (unsigned i = t; i < sizeof sh; i += threads) sh[i] = (unsigned char)(0xc3u ^ i ^ (c << 4) ^ m);
      block.sync();
      switch (m) {
        case 0: { auto g = cg::tiled_partition<1>(block); copy_one(g, g.meta_group_rank(), c, sh, buf->src); break; }
        case 1: { auto g = cg::tiled_partition<2>(block); copy_one(g, g.meta_group_rank(), c, sh, buf->src); break; }
        case 2: { auto g = cg::tiled_partition<8>(block); copy_one(g, g.meta_group_rank(), c, sh, buf->src); break; }
        case 3: { auto g = cg::tiled_partition<32>(block); copy_one(g, g.meta_group_rank(), c, sh, buf->src); break; }
        case 4: {  // one sparse coalesced group per warp
          if ((0x9e3779b9u >> (t % 32)) & 1) {
            auto g = cg::coalesced_threads();
            copy_one(g, t / 32, c, sh, buf->src);
          }
          break;
        }
        default: copy_one(block, 0, c, sh, buf->src); break;
      }
      block.sync();
      for (unsigned i = t; i < sizeof sh; i += threads) buf->out[(m * ncounts + c) * per_case + i] = sh[i];
      block.sync();
    }
  }
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char**) {
  if (argc > 2) return 2;
  static Buffers host;
  for (unsigned i = 0; i < sizeof host.src; ++i) host.src[i] = (unsigned char)(i * 29u + 3u);
  if (argc == 2) host.src[16 + 2 * slot + 20] ^= 1;  // control: one flipped source bit in slot 2
#ifdef __CUDACC__
  Buffers* device;
  check(cudaMalloc(&device, sizeof host));
  check(cudaMemcpy(device, &host, sizeof host, cudaMemcpyHostToDevice));
  sweep<<<1, threads>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[16384];
  emu::shared_region(region, sizeof region);
  Buffers* buf = &host;
  emu::run_grid(1, threads, 0, [&] { sweep(buf); });
#endif
  return std::fwrite(host.out, sizeof host.out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
