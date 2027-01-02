// SPDX-License-Identifier: Apache-2.0
// sync, shfl, any and all of thread_block_tile<64> to <512>, and of their parent-erased copies, in two blocks of 1024 threads.
#include <cooperative_groups.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 2, threads = 1024, widths = 4, words = 10;
// One record of ten words for each width, block and thread: rank and meta, two shuffles, any, all, two reads behind a sync, an erased shuffle.
constexpr unsigned record_words = blocks * threads * widths * words;

__device__ unsigned long long wide(unsigned b, unsigned t, unsigned w) {
  return (static_cast<unsigned long long>(b + 1) << 56) ^ (static_cast<unsigned long long>(w) << 40) ^ (t * 0x9E3779B97F4A7C15ull);
}

template <unsigned W, unsigned Log>
__device__ void phase(unsigned* out, unsigned* first, unsigned* second, bool control, bool skip_sync) {
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<W>(block);
  const unsigned b = blockIdx.x, t = block.thread_rank();
  const unsigned r = tile.meta_group_rank(), lane = tile.thread_rank();
  unsigned* row = out + ((b * widths + Log) * threads + t) * words;

  row[0] = lane | r << 12 | tile.meta_group_size() << 24;
  const unsigned src = (r * 37 + 5 + (control ? 1 : 0)) % W;
  const unsigned long long s1 = tile.shfl(wide(b, t, W), src);
  row[1] = static_cast<unsigned>(s1), row[2] = static_cast<unsigned>(s1 >> 32);
  const int s2 = tile.shfl(static_cast<int>((t * 2654435761u) ^ (b << 28) ^ W), (r * 11 + W / 2 + 3) % W);
  row[3] = static_cast<unsigned>(s2);
  const bool raise = lane == (r * 13 + 5) % W && (r % 3 != 1 || control);
  row[4] = static_cast<unsigned>(tile.any(raise));
  row[5] = static_cast<unsigned>(tile.all(!(lane == (r * 11 + 1) % W && r % 2 == 0)));

  // Another warp of the tile wrote what each thread reads.
  first[t] = 0x80000000u | b << 30 | Log << 24 | t;
  if (skip_sync)
    __syncwarp();
  else
    tile.sync();
  row[6] = first[r * W + (W - 1 - lane)];
  if (r % 2) tile.sync();  // a sibling tile meets once more: each tile has a barrier of its own
  second[t] = 0x20000000u | b << 30 | Log << 24 | (t ^ 0x2aau);
  tile.sync();
  row[7] = second[r * W + (lane + W / 2) % W];

  const cg::thread_block_tile<W> erased = tile;
  const unsigned long long s3 = erased.shfl(wide(b, t, W) ^ 0x5555ull, (src + 5) % W);
  row[8] = static_cast<unsigned>(s3), row[9] = static_cast<unsigned>(s3 >> 32);
  block.sync();
}

__global__ void collectives(unsigned* out, bool control, bool skip_sync) {
  __shared__ unsigned first[threads], second[threads];
  phase<64, 0>(out, first, second, control, skip_sync);
  phase<128, 1>(out, first, second, control, skip_sync);
  phase<256, 2>(out, first, second, control, skip_sync);
  phase<512, 3>(out, first, second, control, skip_sync);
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
  // control: other shuffle sources and one more raised predicate, as GB10 ran it. skip-sync: the CPU build alone, a sync made a __syncwarp.
  const bool control = argc == 2 && !std::strcmp(argv[1], "control");
  const bool skip_sync = argc == 2 && !std::strcmp(argv[1], "skip-sync");
  if (argc > 2 || (argc == 2 && !control && !skip_sync)) return 2;
  static unsigned out[record_words];
#ifdef __CUDACC__
  if (skip_sync) return 2;
  unsigned* device;
  check(cudaMalloc(&device, sizeof out));
  collectives<<<blocks, threads>>>(device, control, false);
  check(cudaGetLastError());
  check(cudaMemcpy(out, device, sizeof out, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char region[16384];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, threads, 0, [&] { collectives(out, control, skip_sync); });
#endif
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out && !std::fflush(stdout) ? 0 : 1;
}
