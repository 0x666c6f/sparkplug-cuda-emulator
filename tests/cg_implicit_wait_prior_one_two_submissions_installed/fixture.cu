// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#ifdef __CUDACC__
#include <cuda/pipeline>
#include <cuda_runtime.h>
#endif

#include <cstddef>

#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
#ifdef __CUDACC__
template <std::size_t N>
using aligned_count = cuda::aligned_size_t<N>;
#else
template <std::size_t N>
struct aligned_count {
  std::size_t value;
  __device__ constexpr operator std::size_t() const { return value; }
};
#endif

constexpr unsigned tile_width = 32;
constexpr unsigned window = 64;
constexpr unsigned alignment = 16;
constexpr unsigned destination_offset = 16;
constexpr unsigned second_source_offset = 32;

__global__ void probe(const unsigned char* source, unsigned char* output) {
  alignas(alignment) __shared__ unsigned char first[window];
  alignas(alignment) __shared__ unsigned char second[window];
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<tile_width>(block);
  const unsigned thread = block.thread_rank();
  first[thread] = static_cast<unsigned char>(0xc0u + thread);
  second[thread] = static_cast<unsigned char>(0x80u + thread);
  block.sync();

  if (tile.meta_group_rank() == 0) {
    cg::memcpy_async(tile, static_cast<void*>(first + destination_offset),
                     static_cast<const void*>(source), aligned_count<alignment>{16});
    cg::memcpy_async(tile, static_cast<void*>(second + destination_offset),
                     static_cast<const void*>(source + second_source_offset),
                     aligned_count<alignment>{16});

    cg::wait_prior<1>(tile);
    for (unsigned i = tile.thread_rank(); i < window; i += tile_width)
      output[i] = first[i];

    cg::wait(tile);
    for (unsigned i = tile.thread_rank(); i < window; i += tile_width)
      output[window + i] = second[i];
  }
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

#endif

int main() {
  alignas(alignment) static unsigned char source[window], output[2 * window];
  for (unsigned i = 0; i < window; ++i)
    source[i] = static_cast<unsigned char>(0x40u + i);
#ifdef __CUDACC__
  unsigned char *device_source, *device_output;
  check(cudaMalloc(&device_source, sizeof source));
  check(cudaMalloc(&device_output, sizeof output));
  check(cudaMemcpy(device_source, source, sizeof source, cudaMemcpyHostToDevice));
  probe<<<1, 2 * tile_width>>>(device_source, device_output);
  check(cudaGetLastError());
  check(cudaMemcpy(output, device_output, sizeof output, cudaMemcpyDeviceToHost));
  check(cudaFree(device_output));
  check(cudaFree(device_source));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 2 * tile_width, 0, [&] { probe(source, output); });
#endif
  return std::fwrite(output, 1, sizeof output, stdout) == sizeof output && !std::fflush(stdout) ? 0 : 1;
}
