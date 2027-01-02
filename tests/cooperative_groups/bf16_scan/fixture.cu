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
constexpr unsigned words = 8;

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

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
// Signed zeros, the largest finite values, infinities, NaNs with payloads,
// subnormals and rounding cases, as 16-bit patterns.
__device__ constexpr std::uint16_t half_specials[16] = {0x0000, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00,
                                                       0x7e01, 0xfe02, 0x0001, 0x8001, 0x3555, 0x0400, 0x3c01, 0x1400};
__device__ constexpr std::uint16_t bf16_specials[16] = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80, 0xff80,
                                                       0x7fc1, 0xffc2, 0x0001, 0x8001, 0x3eab, 0x0080, 0x3f81, 0x3400};

template <class G>
__device__ void measure(std::uint32_t* p, const G& g, unsigned test, bool fault, bool coalesced) {
  const std::uint64_t x0 = operand(test, threadIdx.x);

  const std::uint16_t h0 = test % cases == 0 ? bf16_specials[threadIdx.x % 16] : std::uint16_t(x0);
  const __nv_bfloat16 v = __ushort_as_bfloat16(fault && g.thread_rank() == 0 ? std::uint16_t(h0 ^ 1) : h0);
  p[0] = h0;
  p[1] = g.thread_rank();
  p[2] = __bfloat16_as_ushort(cg::inclusive_scan(g, v, cg::plus<__nv_bfloat16>()));
  p[3] = __bfloat16_as_ushort(cg::inclusive_scan(g, v, cg::less<__nv_bfloat16>()));
  p[4] = __bfloat16_as_ushort(cg::inclusive_scan(g, v, cg::greater<__nv_bfloat16>()));
  p[5] = __bfloat16_as_ushort(cg::exclusive_scan(g, v, cg::plus<__nv_bfloat16>()));
  p[6] = __bfloat16_as_ushort(cg::exclusive_scan(g, v, cg::less<__nv_bfloat16>()));
  p[7] = __bfloat16_as_ushort(cg::exclusive_scan(g, v, cg::greater<__nv_bfloat16>()));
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
