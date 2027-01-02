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

constexpr unsigned blocks = 8, threads = 64, n = blocks * threads, rounds = 3, words = 12;

struct Buffers {
  std::uint32_t a[n], b[n];
  std::uint32_t out[n * words];
};

__device__ std::uint32_t seed(unsigned rank, unsigned round) {
  return (rank * 0x9e3779b9u) ^ (round * 0x85ebca6bu) ^ 0x5bd1e995u;
}

__global__ void sweep(Buffers* buf, bool fault) {
  const cg::grid_group grid = cg::this_grid();
  const unsigned rank = unsigned(grid.thread_rank());
  std::uint32_t* p = buf->out + rank * words;
  p[0] = grid.is_valid();
  p[1] = unsigned(grid.size());
  p[2] = rank;
  // Several generations of the full barrier: each round reads a value that
  // a thread of another block wrote before the barrier.
  std::uint32_t acc = 0;
  for (unsigned round = 0; round < rounds; ++round) {
    std::uint32_t mine = seed(rank, round) + acc;
    if (fault && rank == 0 && round == 0) mine ^= 1;  // control: one flipped bit before the first barrier
    buf->a[rank] = mine;
    grid.sync();
    acc = buf->a[(rank + threads * (round + 1) + 5) % n];
    p[3 + round] = acc;
    grid.sync();  // the next round overwrites a[]
  }
  // Split barrier: what is written before the arrival is visible after the wait.
  buf->b[rank] = acc * 3u + rank;
  auto token = grid.barrier_arrive();
  const std::uint32_t local = acc ^ rank;  // independent work between arrive and wait
  grid.barrier_wait(std::move(token));
  p[6] = buf->b[(rank * 7u + 3u) % n];
  p[7] = local;
  // CUDA stores the grid workspace pointer over the type field, so the
  // generic handle dispatches to no group: type 0, size 0, rank 0.
  const cg::thread_group any = grid;
  p[8] = any.get_type();
  p[9] = unsigned(any.size());
  p[10] = unsigned(any.thread_rank());
  p[11] = grid.get_type() | (cg::grid_group::id << 8);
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
  const bool ordinary = argc == 2 && !std::strcmp(argv[1], "ordinary");
  if (argc == 2 && !fault && !ordinary) return 2;
  static Buffers host;
  for (unsigned i = 0; i < n * words; ++i) host.out[i] = 0xa5a50000u + i;
#ifdef __CUDACC__
  if (ordinary) return 2;  // a grid barrier in an ordinary launch traps on the device
  Buffers* device;
  check(cudaMalloc(&device, sizeof host));
  check(cudaMemcpy(device, &host, sizeof host, cudaMemcpyHostToDevice));
  void* args[] = {&device, const_cast<bool*>(&fault)};
  check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(sweep), dim3(blocks), dim3(threads), args, 0, 0));
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(&host, device, sizeof host, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static thread_local unsigned char region[8192];
  Buffers* buf = &host;
  if (ordinary) {
    emu::shared_region(region, sizeof region);
    emu::run_grid(blocks, threads, 0, [&] { sweep(buf, false); });
    return 0;
  }
  emu::blocks_together(blocks, [] { emu::shared_region(region, sizeof region); });
  emu::run_cooperative_grid(dim3(blocks), dim3(threads), 0, [&] { sweep(buf, fault); });
  emu::blocks_together(1);
#endif
  return std::fwrite(host.out, sizeof host.out, 1, stdout) == 1 && !std::fflush(stdout) ? 0 : 1;
}
