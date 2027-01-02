// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;

constexpr unsigned lanes = 32, cases = 4, widths = 6, masks = 64;
constexpr unsigned dense_blocks = widths * cases, blocks = dense_blocks + masks;
constexpr unsigned words = 16;

__device__ std::uint64_t operand(unsigned test, unsigned t) {
  const std::uint64_t specials[8] = {0ull, 0x8000000000000000ull, 0x7ff8000000001234ull, 0xfff0000000000001ull,
                                     0x00000000ffffffffull, 0xffffffff00000000ull, 0x3ff0000000000000ull,
                                     0x0123456789abcdefull};
  if (test % cases == 0) return specials[t % 8];
  return ((test + 1) * 0x9e3779b97f4a7c15ull) ^ (t * 0xbf58476d1ce4e5b9ull);
}

__device__ void put64(std::uint32_t* p, std::uint64_t v) {
  p[0] = std::uint32_t(v);
  p[1] = std::uint32_t(v >> 32);
}

__device__ int slots[4];

template <class G>
__device__ void measure(std::uint32_t* p, const G& g, unsigned test, bool fault, bool coalesced) {
  const std::uint64_t x0 = operand(test, threadIdx.x);

  const std::uint64_t x = fault && g.thread_rank() == 0 ? (x0 ^ 1) : x0;
  const unsigned t = threadIdx.x;
  const auto record = [&](const cg::coalesced_group& s) {
    put64(p, x0);
    p[2] = s.size();
    p[3] = s.thread_rank();
    p[4] = s.meta_group_rank();
    p[5] = s.meta_group_size();
    p[6] = s.ballot(int(x & 1));
    p[7] = s.any(int(x & 2));
    p[8] = s.all(int(x >> 63));
    put64(p + 9, s.shfl(x, s.size() - 1));
    put64(p + 11, s.shfl_up(x, 1));
    put64(p + 13, s.shfl_down(x, 1));
    s.sync();
    p[15] = s.match_any(unsigned(x & 3));
  };
  switch (test % cases) {
    case 0: record(cg::labeled_partition(g, int((t * 7 + 4) % 5))); break;
    case 1: record(cg::labeled_partition(g, short(-int(t % 3)))); break;
    case 2: record(cg::labeled_partition(g, static_cast<long long>(t % 4) << 40)); break;
    default: record(cg::labeled_partition(g, &slots[t % 3])); break;
  }
}

template <unsigned N>
__device__ void dense(std::uint32_t* p, unsigned test, bool fault) {
  measure(p, cg::tiled_partition<N>(cg::this_thread_block()), test, fault, false);
}

__global__ void sweep(std::uint32_t* out, bool fault) {
  const unsigned b = blockIdx.x, t = threadIdx.x;
  std::uint32_t* p = out + (b * lanes + t) * words;
  if (b < dense_blocks) {
    switch (b / cases) {
      case 0: dense<1>(p, b % cases, fault); break;
      case 1: dense<2>(p, b % cases, fault); break;
      case 2: dense<4>(p, b % cases, fault); break;
      case 3: dense<8>(p, b % cases, fault); break;
      case 4: dense<16>(p, b % cases, fault); break;
      default: dense<32>(p, b % cases, fault); break;
    }
  } else {
    const unsigned j = b - dense_blocks;
    const unsigned mask = j < 32 ? ~0u >> j : 0x9e3779b9u * (j + 1);
    if (mask & (1u << t)) measure(p, cg::coalesced_threads(), j, fault, true);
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
  const bool fault = argc == 2;
  static std::uint32_t out[blocks * lanes * words];
  for (unsigned i = 0; i < blocks * lanes * words; ++i) out[i] = 0xa5a50000u + i;
#ifdef __CUDACC__
  std::uint32_t* device;
  check(cudaMalloc(&device, sizeof out));
  check(cudaMemcpy(device, out, sizeof out, cudaMemcpyHostToDevice));
  sweep<<<blocks, lanes>>>(device, fault);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(out, fault); });
#endif
  return std::fwrite(out, sizeof out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
