// SPDX-License-Identifier: Apache-2.0
// cudaLaunchKernel of kernels with __cluster_dims__: the cluster comes from the kernel, not from the launch.
// One source: nvcc builds it for a GB10 (-x cu), the host compiler for the emulator.
//   check CASE [--capture] [--wrong-peer]
// Each block stores a word in its shared memory, waits on the cluster barrier, and reads the word of rank
// (rank + 1) % size through __cluster_map_shared_rank; thread 0 writes its block's cluster facts. --wrong-peer
// reads rank (rank + 2) % size instead, which the comparison with the expected values has to find.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "last_error.h"
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define BODY                                                                                                   \
  {                                                                                                            \
    extern __shared__ uint32_t word[];                                                                         \
    const unsigned b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);                         \
    const unsigned rank = __clusterRelativeBlockRank(), size = __clusterSizeInBlocks();                        \
    if (threadIdx.x == 0) word[0] = 0x1000u * b + 7u * rank + 1u;                                              \
    __cluster_barrier_arrive();                                                                                \
    __cluster_barrier_wait();                                                                                  \
    const uint32_t* peer = static_cast<const uint32_t*>(__cluster_map_shared_rank(word, (rank + 1u + skip) % size)); \
    if (threadIdx.x == 0) {                                                                                    \
      const dim3 c = __clusterDim(), at = __clusterRelativeBlockIdx(), id = __clusterIdx();                    \
      uint32_t* o = out + b * 12;                                                                              \
      o[0] = rank, o[1] = size, o[2] = c.x, o[3] = c.y, o[4] = c.z, o[5] = at.x, o[6] = at.y, o[7] = at.z;     \
      o[8] = id.x, o[9] = id.y, o[10] = id.z, o[11] = *peer;                                                   \
    }                                                                                                          \
    __cluster_barrier_arrive();                                                                                \
    __cluster_barrier_wait();                                                                                  \
  }
__global__ void __cluster_dims__(2, 1, 1) k2(uint32_t* out, unsigned skip) BODY
__global__ void __cluster_dims__(2, 2, 1) k4(uint32_t* out, unsigned skip) BODY
__global__ void __cluster_dims__(2, 2, 2) k8(uint32_t* out, unsigned skip) BODY
__global__ void __cluster_dims__(8, 1, 1) k8x(uint32_t* out, unsigned skip) BODY
__global__ void __cluster_dims__(3, 4, 1) k12(uint32_t* out, unsigned skip) BODY
__global__ void __cluster_dims__(3, 4, 1) k12_portable(uint32_t* out, unsigned skip) BODY

#ifndef __CUDACC__
alignas(128) thread_local uint32_t word[4096];  // the kernels' extern __shared__ array, with the 4,096 bytes the launch keeps behind it
#endif

using Kernel = void (*)(uint32_t*, unsigned);
struct Case { const char* name; Kernel k; dim3 grid, cluster; bool wide; };
const Case cases[] = {
    {"2x1x1", k2, dim3(8), dim3(2, 1, 1), false},
    {"2x2x1", k4, dim3(4, 6), dim3(2, 2, 1), false},
    {"2x2x2", k8, dim3(4, 2, 4), dim3(2, 2, 2), false},
    {"8x1x1", k8x, dim3(16, 2), dim3(8, 1, 1), false},
    {"3x4x1", k12, dim3(6, 4), dim3(3, 4, 1), true},
    {"3x4x1-portable", k12_portable, dim3(6, 4), dim3(3, 4, 1), false},  // more than 8 blocks without the attribute
    {"2x1x1-grid-3", k2, dim3(3), dim3(2, 1, 1), false},                // not whole clusters
    {"2x2x1-grid-4x3", k4, dim3(4, 3), dim3(2, 2, 1), false},
};

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  bool capture = false, wrong = false;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--capture")) capture = true;
    else if (!std::strcmp(argv[i], "--wrong-peer")) wrong = true;
    else return 2;
  }
  const Case* c = nullptr;
  for (const Case& x : cases)
    if (!std::strcmp(argv[1], x.name)) c = &x;
  if (!c) return 2;
#ifdef __CUDACC__
  cudaDeviceProp d{};
  if (cudaGetDeviceProperties(&d, 0) || d.major != 12 || d.minor != 1 || !std::strstr(d.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  if (c->wide) cudaFuncSetAttribute(c->k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#else
  if (c->wide) emu::non_portable_clusters(c->k, true);  // what cudaFuncSetAttribute(..., NonPortableClusterSizeAllowed, 1) sets
  const unsigned together = c->cluster.x * c->cluster.y * c->cluster.z;
  emu::blocks_together(together, [] { emu::shared_region(word, sizeof word); });
  emu::shared_region(word, sizeof word);
#endif
  const unsigned blocks = c->grid.x * c->grid.y * c->grid.z;
  std::vector<uint32_t> host(size_t(blocks) * 12, 0xEEEEEEEEu);
  uint32_t* out = host.data();
#ifdef __CUDACC__
  cudaMalloc(&out, host.size() * 4);
  cudaMemcpy(out, host.data(), host.size() * 4, cudaMemcpyHostToDevice);
#endif
  unsigned skip = wrong ? 1u : 0u;
  void* args[] = {&out, &skip};
  const int status = cudaLaunchKernel(c->k, c->grid, dim3(64), args, 64, 0);  // the template of cuda_runtime.h
  const int last = cudaGetLastError();
  int sync = 0;
#ifdef __CUDACC__
  sync = cudaDeviceSynchronize();
  cudaMemcpy(host.data(), out, host.size() * 4, cudaMemcpyDeviceToHost);
  cudaFree(out);
#endif
  const int after = cudaGetLastError();
  std::printf("LAUNCH %s status=%d last=%d sync=%d after=%d\n", c->name, status, last, sync, after);
  if (status) return 0;
  // What every block has to hold, from the declared cluster and the grid.
  unsigned bad = 0;
  const dim3 g = c->grid, k = c->cluster;
  const unsigned size = k.x * k.y * k.z;
  for (unsigned z = 0; z < g.z; ++z)
    for (unsigned y = 0; y < g.y; ++y)
      for (unsigned x = 0; x < g.x; ++x) {
        const unsigned b = x + g.x * (y + g.y * z);
        const unsigned ax = x % k.x, ay = y % k.y, az = z % k.z, rank = ax + k.x * (ay + k.y * az);
        const unsigned want_rank = (rank + 1u) % size;
        const unsigned px = x - ax + want_rank % k.x, py = y - ay + want_rank / k.x % k.y, pz = z - az + want_rank / (k.x * k.y);
        const unsigned pb = px + g.x * (py + g.y * pz);
        const uint32_t want[12] = {rank, size, k.x, k.y, k.z, ax, ay, az, x / k.x, y / k.y, z / k.z, 0x1000u * pb + 7u * want_rank + 1u};
        const uint32_t* o = &host[size_t(b) * 12];
        if (capture) {
          std::printf("BLOCK %u", b);
          for (int i = 0; i < 12; ++i) std::printf(" %u", o[i]);
          std::putchar('\n');
        }
        bad += std::memcmp(o, want, sizeof want) != 0;
      }
  if (wrong) {
    std::fprintf(stderr, "FAIL: %u of %u blocks differ from what the declared cluster gives\n", bad, blocks);
    return bad ? 1 : 2;
  }
  if (bad) {
    std::fprintf(stderr, "ERROR %u of %u blocks differ from what the declared cluster gives\n", bad, blocks);
    return 1;
  }
  std::printf("cluster_dims_basic_launch %s: %u blocks in clusters of %u from __cluster_dims__\n", c->name, blocks, size);
  return 0;
}
