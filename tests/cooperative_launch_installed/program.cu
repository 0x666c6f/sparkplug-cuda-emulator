// SPDX-License-Identifier: Apache-2.0
// cudaLaunchCooperativeKernel on a GB10: a grid-wide sync, the configurations it refuses, the largest co-resident grid, and cudaGetLastError.
// nvcc -std=c++17 -arch=sm_121a program.cu
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace cg = cooperative_groups;

// Each thread writes its rank, the grid syncs, then each thread reads its mirror's word.
__global__ void mirror(int* words, int* out) {
  cg::grid_group g = cg::this_grid();
  const unsigned rank = g.thread_rank(), size = unsigned(g.size());
  words[rank] = int(rank * 3 + 1);
  g.sync();
  out[rank] = words[size - 1 - rank];
}
__global__ void empty(int*, int*) {}
static void host_only() {}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); const int s_ = int(cudaDeviceSynchronize()); printf("%s: error %d, last %d, sync %d\n", what, e_, l_, s_); } while (0)

int main() {
  int *words, *out;
  cudaMalloc(&words, 4 << 20); cudaMalloc(&out, 4 << 20);
  int attr = -1; cudaDeviceGetAttribute(&attr, cudaDevAttrCooperativeLaunch, 0); printf("cooperative attribute %d\n", attr);
  for (dim3 grid : {dim3(1), dim3(2), dim3(5), dim3(2, 3, 2)}) for (unsigned threads : {32u, 96u}) {
    const unsigned n = grid.x * grid.y * grid.z * threads;
    cudaMemset(out, 0xff, 4 * n);
    void* args[] = {&words, &out};
    const int e = cudaLaunchCooperativeKernel((const void*)mirror, grid, dim3(threads), args, 0, 0), s = cudaDeviceSynchronize();
    static int h[4096]; cudaMemcpy(h, out, 4 * n, cudaMemcpyDeviceToHost);
    unsigned long long sum = 0; bool ok = true;
    for (unsigned i = 0; i < n; ++i) { sum += unsigned(h[i]) * (i + 1); ok &= h[i] == int((n - 1 - i) * 3 + 1); }
    printf("mirror %u %u %u x %u: error %d sync %d, mirrored %d, sum %llu, first %d last %d\n", grid.x, grid.y, grid.z, threads, e, s, ok, sum, h[0], h[n - 1]);
  }
  void* args[] = {&words, &out};
  // the most blocks of `empty` that fit at once: 24 per processor of 48 for 32 threads; 6 per processor for 256
  for (unsigned threads : {32u, 256u}) for (int extra : {0, 1}) {
    int per = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, empty, threads, 0);
    const unsigned blocks = unsigned(per) * 48 + extra;
    char what[96]; snprintf(what, sizeof what, "largest %u threads, %d per processor, %u blocks", threads, per, blocks);
    LAST(what, cudaLaunchCooperativeKernel((const void*)empty, dim3(blocks), dim3(threads), args, 0, 0));
  }
  LAST("block 1025", cudaLaunchCooperativeKernel((const void*)empty, dim3(1), dim3(1025), args, 0, 0));
  LAST("block 0", cudaLaunchCooperativeKernel((const void*)empty, dim3(1), dim3(0), args, 0, 0));
  LAST("grid 0", cudaLaunchCooperativeKernel((const void*)empty, dim3(0), dim3(32), args, 0, 0));
  LAST("shared 49153", cudaLaunchCooperativeKernel((const void*)empty, dim3(1), dim3(32), args, 49153, 0));
  LAST("null function", cudaLaunchCooperativeKernel((const void*)nullptr, dim3(1), dim3(32), args, 0, 0));
  LAST("not a kernel", cudaLaunchCooperativeKernel((const void*)&host_only, dim3(1), dim3(32), args, 0, 0));
  cudaLaunchCooperativeKernel((const void*)empty, dim3(1), dim3(1025), args, 0, 0);
  LAST("then a good one", cudaLaunchCooperativeKernel((const void*)empty, dim3(1), dim3(32), args, 0, 0));
  LAST("typed", cudaLaunchCooperativeKernel(empty, dim3(2), dim3(32), args, 0, 0));
}
