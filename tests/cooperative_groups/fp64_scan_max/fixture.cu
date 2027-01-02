// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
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
constexpr unsigned words = 8;

__device__ double from_bits(std::uint64_t b) {
  double v;
  std::memcpy(&v, &b, sizeof v);
  return v;
}

__device__ std::uint64_t to_bits(double v) {
  std::uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  return b;
}

__device__ std::uint64_t operand(unsigned test, unsigned t) {
  const std::uint64_t specials[16] = {0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x0000000000000001ull, 0x8000000000000001ull, 0x7fefffffffffffffull, 0xffefffffffffffffull, 0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000001234ull, 0xfff8000000005678ull, 0x7ff0000000000001ull, 0x000fffffffffffffull, 0x3fb999999999999aull, 0x0010000000000000ull};
  switch (test % cases) {
    case 0: return specials[t % 16];
    case 1: return 0x3ff0000000000000ull + t * 0x0000000000100001ull;
    case 2: return (t % 3) ? 0x3fb999999999999aull : 0xbfd3333333333333ull;
    default: return ((test + 1) * 0x9e3779b97f4a7c15ull) ^ (t * 0xbf58476d1ce4e5b9ull);
  }
}

template <class G>
__device__ void measure(std::uint32_t* p, const G& group, unsigned test, bool fault) {
  const std::uint64_t x = operand(test, threadIdx.x);
  // The control flips bit 0 of the rank-0 operand before both scans.
  const double y = from_bits(fault && group.thread_rank() == 0 ? (x ^ 1) : x);
  const std::uint64_t inc = to_bits(cg::inclusive_scan(group, y, cg::greater<double>()));
  const std::uint64_t exc = to_bits(cg::exclusive_scan(group, y, cg::greater<double>()));
  p[0] = std::uint32_t(x);
  p[1] = std::uint32_t(x >> 32);
  p[2] = group.thread_rank();
  p[3] = group.size();
  p[4] = std::uint32_t(inc);
  p[5] = std::uint32_t(inc >> 32);
  p[6] = std::uint32_t(exc);
  p[7] = std::uint32_t(exc >> 32);
}

template <unsigned N>
__device__ void dense(std::uint32_t* p, unsigned test, bool fault) {
  measure(p, cg::tiled_partition<N>(cg::this_thread_block()), test, fault);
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
    if (mask & (1u << t)) measure(p, cg::coalesced_threads(), j, fault);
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
