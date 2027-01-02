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
constexpr unsigned words = 20;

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

template <class G>
__device__ void measure(std::uint32_t* p, const G& g, unsigned test, bool fault, bool coalesced) {
  const std::uint64_t x0 = operand(test, threadIdx.x);

  const unsigned r = g.thread_rank();
  const unsigned k = test % cases == 3 ? 0u : (threadIdx.x * 7u + test * 3u) % 4u;
  const unsigned pick = fault && r == 0 ? (k + 1) % 4 : k;
  const int si[4] = {-1, 7, int(0x80000000u), 0};
  const unsigned ui[4] = {0xffffffffu, 7u, 0x80000000u, 0u};
  const long long sl[4] = {-1ll, 0xffffffffll, 0x100000000ll, -0x100000000ll};
  const unsigned long long ul[4] = {0ull, 1ull << 63, 0xffffffffull, 0xffffffff00000000ull};
  const unsigned fb[4] = {0x00000000u, 0x80000000u, 0x7fc00001u, 0x7fc00002u};
  const unsigned long long db[4] = {0ull, 0x8000000000000000ull, 0x7ff8000000000001ull, 0x7ff8000100000001ull};
  float f;
  double d;
  std::memcpy(&f, &fb[pick], sizeof f);
  std::memcpy(&d, &db[pick], sizeof d);
  p[0] = pick;
  p[1] = r;
  int pred = -1;
  p[2] = g.match_any(si[pick]);
  p[3] = g.match_all(si[pick], pred);
  p[4] = unsigned(pred);
  p[5] = g.match_any(ui[pick]);
  p[6] = g.match_all(ui[pick], pred);
  p[7] = unsigned(pred);
  p[8] = g.match_any(sl[pick]);
  p[9] = g.match_all(sl[pick], pred);
  p[10] = unsigned(pred);
  p[11] = g.match_any(ul[pick]);
  p[12] = g.match_all(ul[pick], pred);
  p[13] = unsigned(pred);
  p[14] = g.match_any(f);
  p[15] = g.match_all(f, pred);
  p[16] = unsigned(pred);
  p[17] = g.match_any(d);
  p[18] = g.match_all(d, pred);
  p[19] = unsigned(pred);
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
