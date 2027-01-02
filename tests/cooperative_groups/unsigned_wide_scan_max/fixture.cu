// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
using Value = unsigned long long;

constexpr unsigned lanes = 32, cases = 4, widths = 6, masks = 64;
constexpr unsigned dense_blocks = widths * cases, blocks = dense_blocks + masks;
constexpr unsigned words = 8;

__device__ Value operand(unsigned test, unsigned t) {
  const Value specials[16] = {Value(LLONG_MAX), Value(LLONG_MIN), Value(-1LL), Value(1LL), Value(0LL), Value(0xffffffffLL), Value(0x100000000LL), Value(-0x100000000LL), Value(-0xffffffffLL), Value(0x7fffffff80000000LL), Value(LLONG_MIN + 1), Value(0x5555555555555555LL), Value(-0x5555555555555556LL), Value(0x80000000LL), Value(-0x80000000LL), Value(0x123456789abcdefLL)};
  switch (test % cases) {
    case 0: return specials[t % 16];
    case 1: return (t & 1) ? ULLONG_MAX : 0ull;
    case 2: return (t % 3) ? Value(-1) : Value(t * 0x1111u);
    default: return (static_cast<Value>(((test + 1) * 0x9e3779b97f4a7c15ull) ^ (t * 0xbf58476d1ce4e5b9ull)));
  }
}

template <class G>
__device__ void measure(std::uint32_t* p, const G& group, unsigned test, bool fault) {
  const Value x = operand(test, threadIdx.x);
  // The control flips bit 0 of the rank-0 operand before both scans.
  const Value y = fault && group.thread_rank() == 0 ? Value(x ^ 1) : x;
  const Value inc = cg::inclusive_scan(group, y, cg::greater<Value>());
  const Value exc = cg::exclusive_scan(group, y, cg::greater<Value>());
  p[0] = std::uint32_t(std::uint64_t(x)); p[1] = std::uint32_t(std::uint64_t(x) >> 32);
  p[2] = group.thread_rank();
  p[3] = group.size();
  p[4] = std::uint32_t(std::uint64_t(inc)); p[5] = std::uint32_t(std::uint64_t(inc) >> 32);
  p[6] = std::uint32_t(std::uint64_t(exc)); p[7] = std::uint32_t(std::uint64_t(exc) >> 32);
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
