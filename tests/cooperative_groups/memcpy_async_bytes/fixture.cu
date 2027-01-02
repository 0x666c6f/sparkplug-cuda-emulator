// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;

constexpr unsigned threads = 64, window = 144, source_bytes = 512;
__device__ constexpr unsigned dst_offsets[] = {0, 1, 2, 3, 4, 8};
__device__ constexpr unsigned src_offsets[] = {0, 1, 2, 4, 5, 8, 12};
__device__ constexpr unsigned sizes[] = {0, 1, 3, 15, 16, 17, 64, 100};
constexpr unsigned nd = 6, ns = 7, nz = 8, cases = nd * ns * nz;
// Shared destination for every case, then a global destination for every case.
constexpr unsigned out_bytes = 2 * cases * window;

struct Buffers {
  alignas(16) unsigned char src[source_bytes];
  alignas(16) unsigned char global_dst[cases][window];
  unsigned char out[out_bytes];
};

// CUDA 13.5 copies 2-byte units when the lowest set bit of (src ^ dst) & 15
// is 2; between two odd addresses that traps on the device, so those
// combinations are skipped here and checked on the CPU, where they stop.
__device__ bool traps(unsigned d, unsigned s, unsigned z) {
  const unsigned diff = (d ^ s) & 15;
  return z >= 2 && (diff & 3) == 2 && (d & 1);
}

__global__ void sweep(Buffers* buf, bool trap) {
  if (trap) {
    alignas(16) __shared__ unsigned char probe[16];
    cg::memcpy_async(cg::this_thread_block(), static_cast<void*>(probe + 3), static_cast<const void*>(buf->src + 1), 8);
    cg::wait(cg::this_thread_block());
    return;
  }
  alignas(16) __shared__ unsigned char sh[window];
  const auto block = cg::this_thread_block();
  const unsigned t = threadIdx.x;
  for (unsigned c = 0; c < cases; ++c) {
    const unsigned d = dst_offsets[c / (ns * nz)], s = src_offsets[c / nz % ns], z = sizes[c % nz];
    for (unsigned i = t; i < window; i += threads) sh[i] = (unsigned char)(0xc3u ^ i ^ c);
    block.sync();
    if (!traps(d, s, z)) {
      cg::memcpy_async(block, static_cast<void*>(sh + d), static_cast<const void*>(buf->src + s), z);
      cg::wait(block);
    }
    for (unsigned i = t; i < window; i += threads) buf->out[c * window + i] = sh[i];
    block.sync();
  }
  for (unsigned c = 0; c < cases; ++c) {
    const unsigned d = dst_offsets[c / (ns * nz)], s = src_offsets[c / nz % ns], z = sizes[c % nz];
    if (!traps(d, s, z))
      cg::memcpy_async(block, static_cast<void*>(buf->global_dst[c] + d), static_cast<const void*>(buf->src + s), z);
  }
  cg::wait(block);
  for (unsigned c = 0; c < cases; ++c)
    for (unsigned i = t; i < window; i += threads) buf->out[(cases + c) * window + i] = buf->global_dst[c][i];
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  if (argc > 2) return 2;
  const bool fault = argc == 2 && !std::strcmp(argv[1], "fault");
  const bool trap = argc == 2 && !std::strcmp(argv[1], "trap");
  if (argc == 2 && !fault && !trap) return 2;
  static Buffers host;
  for (unsigned i = 0; i < source_bytes; ++i) host.src[i] = (unsigned char)(i * 37u + 11u);
  if (fault) host.src[40] ^= 1;  // control: one flipped source bit
  for (unsigned c = 0; c < cases; ++c)
    for (unsigned i = 0; i < window; ++i) host.global_dst[c][i] = (unsigned char)(0x5au ^ i ^ c);
#ifdef __CUDACC__
  Buffers* device;
  check(cudaMalloc(&device, sizeof host));
  check(cudaMemcpy(device, &host, sizeof host, cudaMemcpyHostToDevice));
  sweep<<<1, threads>>>(device, trap);  // trap: the device reports a misaligned address
  check(cudaGetLastError());
  check(cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  Buffers* buf = &host;
  emu::run_grid(1, threads, 0, [&] { sweep(buf, trap); });
#endif
  return std::fwrite(host.out, sizeof host.out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
