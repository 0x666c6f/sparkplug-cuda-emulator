// SPDX-License-Identifier: Apache-2.0
// The deprecated memcpy_async, wait and wait_prior with an nvcuda::experimental::pipeline, this_thread_block with a
// block_tile_memory, and the conversion operator of a tile to its parent-erased type.
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cuda_pipeline.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 2, threads = 64, tiles = threads / 32;
// The three copies of each tile: elements of the destination and of the source; the shorter count is copied.
constexpr unsigned a_dst = 37, a_src = 41, b_dst = 64, b_src = 50, c_dst = 30, c_src = 23;
constexpr unsigned a_n = 37, b_n = 50, c_n = 23;
constexpr unsigned meta_words = 4, thread_words = 6, copied_words = a_n + b_n + (c_n + 1) / 2;
constexpr unsigned block_words = meta_words + threads * thread_words + tiles * copied_words;
constexpr unsigned total_words = blocks * block_words;
constexpr unsigned source_words = blocks * tiles * (a_src + b_src) + blocks * tiles * c_src;  // ints, then shorts in pairs

__global__ void forms(const int* source, unsigned* out, bool early_read) {
  __shared__ cg::block_tile_memory<threads> scratch;
  __shared__ int a[tiles][a_dst], b[tiles][b_dst];
  __shared__ short c[tiles][c_dst];
  const cg::thread_block block = cg::this_thread_block(scratch);
  const unsigned t = block.thread_rank(), bid = blockIdx.x;
  unsigned* row = out + bid * block_words;
  if (t == 0) {
    row[0] = sizeof(cg::block_tile_memory<threads>);
    row[1] = alignof(cg::block_tile_memory<threads>);
    row[2] = sizeof(cg::block_tile_memory<>);
    row[3] = block.size();
  }

  auto tile = cg::tiled_partition<32>(block);
  const cg::thread_block_tile<32> erased = tile.operator cg::thread_block_tile<32>();
  const cg::thread_block_tile<16> half = cg::tiled_partition<16>(tile);  // converted implicitly
  unsigned* mine = row + meta_words + t * thread_words;
  mine[0] = erased.thread_rank() | erased.meta_group_rank() << 8 | erased.meta_group_size() << 16;
  mine[1] = half.thread_rank() | half.meta_group_rank() << 8 | half.meta_group_size() << 16;
  mine[2] = erased.shfl(t * 7 + bid, (t * 5 + 3) % 32);
  mine[3] = half.shfl(t * 11 + bid, 15 - half.thread_rank());
  mine[4] = erased.ballot((t * 3 + bid) % 5 == 0);
  mine[5] = static_cast<unsigned>(half.any(t % 16 == 9));

  const unsigned k = tile.meta_group_rank(), lane = tile.thread_rank();
  const int* ints = source + (bid * tiles + k) * (a_src + b_src);
  const short* shorts = reinterpret_cast<const short*>(source + blocks * tiles * (a_src + b_src)) + (bid * tiles + k) * c_src;
  nvcuda::experimental::pipeline pipe;
  cg::memcpy_async(tile, a[k], a_dst, ints, a_src, pipe);           // batch 0
  cg::memcpy_async(tile, b[k], b_dst, ints + a_src, b_src, pipe);   // batch 1
  cg::wait_prior<1>(tile, pipe);                                     // batch 0 is in
  unsigned* copied = row + meta_words + threads * thread_words + k * copied_words;
  for (unsigned i = 31 - lane; i < a_n; i += 32) copied[i] = static_cast<unsigned>(a[k][i]);
  cg::memcpy_async(tile, c[k], c_dst, shorts, c_src, pipe);          // batch 2
  if (!early_read) cg::wait(tile, pipe, 2);                          // waits for all but the last batch: 1 is in
  for (unsigned i = 31 - lane; i < b_n; i += 32) copied[a_n + i] = static_cast<unsigned>(b[k][i]);
  cg::wait_prior<0>(tile, pipe);
  for (unsigned i = 31 - lane; i < (c_n + 1) / 2; i += 32) {
    const unsigned low = static_cast<unsigned short>(c[k][2 * i]);
    const unsigned high = 2 * i + 1 < c_n ? static_cast<unsigned short>(c[k][2 * i + 1]) : 0u;
    copied[a_n + b_n + i] = low | high << 16;
  }
}

static void fill(int* source) {
  for (unsigned i = 0; i < source_words; ++i) source[i] = static_cast<int>(i * 2654435761u ^ 0x5bd1e995u);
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
  // early-read: the CPU build alone, the second batch read without the wait before it.
  const bool early_read = argc == 2 && !std::strcmp(argv[1], "early-read");
  if (argc > 2 || (argc == 2 && !early_read)) return 2;
  static int source[source_words];
  static unsigned out[total_words];
  fill(source);
#ifdef __CUDACC__
  if (early_read) return 2;
  int* device_source;
  unsigned* device_out;
  check(cudaMalloc(&device_source, sizeof source));
  check(cudaMalloc(&device_out, sizeof out));
  check(cudaMemcpy(device_source, source, sizeof source, cudaMemcpyHostToDevice));
  forms<<<blocks, threads>>>(device_source, device_out, false);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device_out, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device_out));
  check(cudaFree(device_source));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, threads, 0, [&] { forms(source, out, early_read); });
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
