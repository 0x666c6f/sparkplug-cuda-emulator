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

// A byte count with a static alignment, the shape memcpy_async accepts
// for cuda::aligned_size_t<N>.
template <std::size_t N>
struct aligned {
  std::size_t value;
  __host__ __device__ constexpr operator std::size_t() const { return value; }
};
struct alignas(16) Quad { int word[4]; };

struct Case { unsigned kind, d, s, a, b; };
// kind: 0 int* bytes, 1 double* bytes, 2 Quad* bytes, 3/4/5 void* with
// aligned<4/8/16> bytes, 6 short elements, 7 int elements, 8 char elements,
// 9 int elements with aligned<16> layouts. d and s are byte offsets.
__device__ constexpr Case table[] = {
  {0, 0, 0, 0, 0}, {0, 4, 0, 6, 0}, {0, 4, 8, 12, 0}, {0, 12, 4, 17, 0}, {0, 0, 4, 64, 0}, {0, 8, 0, 100, 0},
  {1, 0, 0, 8, 0}, {1, 8, 0, 12, 0}, {1, 0, 8, 20, 0}, {1, 16, 8, 64, 0}, {1, 8, 16, 100, 0},
  {2, 0, 0, 16, 0}, {2, 16, 0, 20, 0}, {2, 0, 16, 48, 0}, {2, 32, 16, 100, 0},
  {3, 4, 0, 10, 0}, {3, 0, 4, 64, 0}, {3, 8, 12, 99, 0},
  {4, 8, 0, 20, 0}, {4, 0, 8, 64, 0}, {4, 16, 8, 101, 0},
  {5, 16, 0, 20, 0}, {5, 0, 16, 64, 0}, {5, 32, 16, 100, 0},
  {6, 0, 0, 5, 9}, {6, 2, 0, 7, 3}, {6, 2, 6, 20, 20}, {6, 4, 2, 33, 40}, {6, 6, 10, 9, 1},
  {7, 0, 0, 5, 9}, {7, 4, 8, 12, 7}, {7, 8, 4, 0, 3},
  {8, 1, 2, 20, 30}, {8, 5, 1, 40, 33}, {8, 0, 0, 50, 60},
  {9, 0, 0, 5, 9}, {9, 16, 32, 12, 13}, {9, 32, 16, 3, 30},
};
constexpr unsigned cases = sizeof(table) / sizeof(table[0]), threads = 64, window = 176;

struct Buffers {
  alignas(16) unsigned char src[256];
  unsigned char out[cases * window];
};

template <class G>
__device__ void issue(const G& g, const Case& c, unsigned char* dst, const unsigned char* src) {
  switch (c.kind) {
    case 0: cg::memcpy_async(g, reinterpret_cast<int*>(dst + c.d), reinterpret_cast<const int*>(src + c.s), c.a); break;
    case 1: cg::memcpy_async(g, reinterpret_cast<double*>(dst + c.d), reinterpret_cast<const double*>(src + c.s), c.a); break;
    case 2: cg::memcpy_async(g, reinterpret_cast<Quad*>(dst + c.d), reinterpret_cast<const Quad*>(src + c.s), c.a); break;
    case 3: cg::memcpy_async(g, static_cast<void*>(dst + c.d), static_cast<const void*>(src + c.s), aligned<4>{c.a}); break;
    case 4: cg::memcpy_async(g, static_cast<void*>(dst + c.d), static_cast<const void*>(src + c.s), aligned<8>{c.a}); break;
    case 5: cg::memcpy_async(g, static_cast<void*>(dst + c.d), static_cast<const void*>(src + c.s), aligned<16>{c.a}); break;
    case 6:
      cg::memcpy_async(g, reinterpret_cast<short*>(dst + c.d), std::size_t(c.a), reinterpret_cast<const short*>(src + c.s), std::size_t(c.b));
      break;
    case 7:
      cg::memcpy_async(g, reinterpret_cast<int*>(dst + c.d), std::size_t(c.a), reinterpret_cast<const int*>(src + c.s), std::size_t(c.b));
      break;
    case 8:
      cg::memcpy_async(g, reinterpret_cast<char*>(dst + c.d), std::size_t(c.a), reinterpret_cast<const char*>(src + c.s), std::size_t(c.b));
      break;
    default:
      cg::memcpy_async(g, reinterpret_cast<int*>(dst + c.d), aligned<16>{c.a}, reinterpret_cast<const int*>(src + c.s), aligned<16>{c.b});
      break;
  }
}

__global__ void sweep(Buffers* buf) {
  alignas(16) __shared__ unsigned char sh[window];
  const auto block = cg::this_thread_block();
  for (unsigned c = 0; c < cases; ++c) {
    for (unsigned i = threadIdx.x; i < window; i += threads) sh[i] = (unsigned char)(0xc3u ^ i ^ c);
    block.sync();
    issue(block, table[c], sh, buf->src);
    cg::wait(block);
    for (unsigned i = threadIdx.x; i < window; i += threads) buf->out[c * window + i] = sh[i];
    block.sync();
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
  for (unsigned i = 0; i < sizeof host.src; ++i) host.src[i] = (unsigned char)(i * 53u + 7u);
  if (argc == 2) host.src[44] ^= 1;  // control: one flipped source bit
#ifdef __CUDACC__
  Buffers* device;
  check(cudaMalloc(&device, sizeof host));
  check(cudaMemcpy(device, &host, sizeof host, cudaMemcpyHostToDevice));
  sweep<<<1, threads>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  Buffers* buf = &host;
  emu::run_grid(1, threads, 0, [&] { sweep(buf); });
#endif
  return std::fwrite(host.out, sizeof host.out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
