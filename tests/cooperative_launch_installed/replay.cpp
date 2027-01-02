// SPDX-License-Identifier: Apache-2.0
// program.cu (GPU gate 2359) on the installed emulator, line for line where the emulator can run it.
// --wrong: the mirror reads its own word, the largest grids have one block fewer, the bad blocks have 1,024 threads, the refused functions are a
// kernel, and the failing launch before "then a good one" is left out. Each part of gb10.txt must then differ.
#include <cuda_runtime.h>
#include <block_occupancy.h>
#include <launch_ex.h>
#include <last_error.h>  // cudaGetLastError, which the installed C API does not export yet

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

static int wrong = 0;
// The grid rank and size as cg::this_grid() gives them, and its sync as emu::grid_sync (the installed cooperative_groups.h has no grid_group yet).
static void mirror(int* words, int* out) {
  const dim3 grid = emu::B.grid, dims = emu::B.dims;
  const unsigned block = emu::B.idx.x + grid.x * (emu::B.idx.y + grid.y * emu::B.idx.z);
  const unsigned rank = block * (dims.x * dims.y * dims.z) + emu::thread_number(*emu::B.cur);
  const unsigned size = grid.x * grid.y * grid.z * dims.x * dims.y * dims.z;
  words[rank] = int(rank * 3 + 1);
  emu::grid_sync();
  out[rank] = words[wrong ? rank : size - 1 - rank];
}
static void empty(int*, int*) {}
static void host_only() {}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); const int s_ = int(cudaDeviceSynchronize()); printf("%s: error %d, last %d, sync %d\n", what, e_, l_, s_); } while (0)

int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  std::vector<int> words(1 << 20), out(1 << 20);
  int* w = words.data(); int* o = out.data();
  const auto m = emu::bind_cooperative_launch(&mirror), e = emu::bind_cooperative_launch(&empty);
  const emu::EmptyKernelOccupancyBinding profile((const void*)&empty);
  for (dim3 grid : {dim3(1), dim3(2), dim3(5), dim3(2, 3, 2)}) for (unsigned threads : {32u, 96u}) {
    const unsigned n = grid.x * grid.y * grid.z * threads;
    std::memset(o, 0xff, 4 * n);
    void* args[] = {&w, &o};
    const int err = cudaLaunchCooperativeKernel((const void*)&mirror, grid, dim3(threads), args, 0, 0), s = cudaDeviceSynchronize();
    unsigned long long sum = 0; bool ok = true;
    for (unsigned i = 0; i < n; ++i) { sum += unsigned(o[i]) * (i + 1); ok &= o[i] == int((n - 1 - i) * 3 + 1); }
    printf("mirror %u %u %u x %u: error %d sync %d, mirrored %d, sum %llu, first %d last %d\n", grid.x, grid.y, grid.z, threads, err, s, ok, sum, o[0], o[n - 1]);
  }
  void* args[] = {&w, &o};
  for (unsigned threads : {32u, 256u}) for (int extra : {0, 1}) {
    int per = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, (const void*)&empty, threads, 0);
    const unsigned blocks = unsigned(per) * 48 + extra;
    if (!extra) continue;  // a GB10 runs these; more than 256 blocks side by side are too many for the emulator (cudaErrorNotSupported)
    char what[96]; snprintf(what, sizeof what, "largest %u threads, %d per processor, %u blocks", threads, per, blocks);
    LAST(what, cudaLaunchCooperativeKernel((const void*)&empty, dim3(blocks - wrong * 900), dim3(threads), args, 0, 0));
  }
  LAST("block 1025", cudaLaunchCooperativeKernel((const void*)&empty, dim3(1), dim3(1025 - wrong), args, 0, 0));
  LAST("block 0", cudaLaunchCooperativeKernel((const void*)&empty, dim3(1), dim3(0 + 32 * wrong), args, 0, 0));
  LAST("grid 0", cudaLaunchCooperativeKernel((const void*)&empty, dim3(0 + wrong), dim3(32), args, 0, 0));
  LAST("shared 49153", cudaLaunchCooperativeKernel((const void*)&empty, dim3(1), dim3(32), args, 49153 - wrong, 0));
  LAST("null function", cudaLaunchCooperativeKernel(wrong ? (const void*)&empty : nullptr, dim3(1), dim3(32), args, 0, 0));
  LAST("not a kernel", cudaLaunchCooperativeKernel(wrong ? (const void*)&empty : (const void*)&host_only, dim3(1), dim3(32), args, 0, 0));
  if (!wrong) cudaLaunchCooperativeKernel((const void*)&empty, dim3(1), dim3(1025), args, 0, 0);
  LAST("then a good one", cudaLaunchCooperativeKernel((const void*)&empty, dim3(1), dim3(32), args, 0, 0));
  LAST("typed", cudaLaunchCooperativeKernel(empty, dim3(2), dim3(32), args, 0, 0));
  (void)m; (void)e;
}
