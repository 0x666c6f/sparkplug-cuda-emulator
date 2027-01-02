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

// Four batches in flight; each region is read only after wait_prior<N>
// guarantees that its batch has landed.
constexpr unsigned threads = 64, stages = 4, region = 256, groups_max = 2, rounds = 3;
constexpr unsigned per_round = groups_max * stages * region;

struct Buffers {
  alignas(16) unsigned char src[rounds * per_round + 64];
  unsigned char out[2 * rounds * per_round];
};

template <class G>
__device__ void pipeline(const G& g, unsigned group, unsigned round, unsigned char* sh, const unsigned char* src,
                         unsigned char* out) {
  unsigned char* r = sh + group * stages * region;
  const unsigned char* from = src + round * per_round + group * stages * region;
  for (unsigned k = 0; k < stages; ++k)
    cg::memcpy_async(g, static_cast<void*>(r + k * region), static_cast<const void*>(from + k * region + 16 * k),
                     aligned<16>{region - 16 * k});
  const unsigned t = unsigned(g.thread_rank()), n = unsigned(g.size());
  unsigned char* o = out + group * stages * region;
  cg::wait_prior<3>(g);
  for (unsigned i = t; i < region; i += n) o[0 * region + i] = r[0 * region + i];
  cg::wait_prior<2>(g);
  for (unsigned i = t; i < region; i += n) o[1 * region + i] = r[1 * region + i];
  cg::wait_prior<1>(g);
  for (unsigned i = t; i < region; i += n) o[2 * region + i] = r[2 * region + i];
  cg::wait(g);
  for (unsigned i = t; i < region; i += n) o[3 * region + i] = r[3 * region + i];
}

__global__ void sweep(Buffers* buf) {
  alignas(16) __shared__ unsigned char sh[groups_max * stages * region];
  const auto block = cg::this_thread_block();
  for (unsigned mode = 0; mode < 2; ++mode) {
    for (unsigned round = 0; round < rounds; ++round) {
      for (unsigned i = threadIdx.x; i < sizeof sh; i += threads) sh[i] = (unsigned char)(0x3cu ^ i ^ round ^ (mode << 7));
      block.sync();
      unsigned char* out = buf->out + (mode * rounds + round) * per_round;
      if (mode == 0) {
        pipeline(block, 0, round, sh, buf->src, out);
        // the second half of the slot stays as written above
        for (unsigned i = threadIdx.x; i < stages * region; i += threads) out[stages * region + i] = sh[stages * region + i];
      } else {
        const auto tile = cg::tiled_partition<32>(block);
        pipeline(tile, tile.meta_group_rank(), round, sh, buf->src, out);
      }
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
  for (unsigned i = 0; i < sizeof host.src; ++i) host.src[i] = (unsigned char)(i * 101u + 17u);
  if (argc == 2) host.src[per_round + 2 * region + 40] ^= 1;  // control: one flipped source bit
#ifdef __CUDACC__
  Buffers* device;
  check(cudaMalloc(&device, sizeof host));
  check(cudaMemcpy(device, &host, sizeof host, cudaMemcpyHostToDevice));
  sweep<<<1, threads>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region_[8192];
  emu::shared_region(region_, sizeof region_);
  Buffers* buf = &host;
  emu::run_grid(1, threads, 0, [&] { sweep(buf); });
#endif
  return std::fwrite(host.out, sizeof host.out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
