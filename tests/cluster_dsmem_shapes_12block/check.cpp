// SPDX-License-Identifier: Apache-2.0
// 12-block clusters of four shapes, 6x2x1, 3x4x1, 2x3x2 and 1x4x3, each launched as 2 clusters side by side in x.
// Every block records what the cluster queries give it (__clusterRelativeBlockRank, __clusterRelativeBlockIdx,
// __clusterIdx, __clusterDim, __clusterGridDimInClusters, __clusterSizeInBlocks) and the word it loads through
// __cluster_map_shared_rank from its neighbour at (x+1, y, z+1), wrapped inside the cluster, with the rank that
// CUDA defines: x + dim.x * (y + dim.y * z). The control computes the rank with x and y swapped.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kRanks = 12;
constexpr unsigned kFields = 16;  // rank, idx xyz, cluster xyz, dim xyz, grid xyz, size, loaded, mapped rank

struct Shape {
  const char* name;
  unsigned x, y, z;
};
constexpr Shape kShapes[] = {{"6x2x1", 6, 2, 1}, {"3x4x1", 3, 4, 1}, {"2x3x2", 2, 3, 2}, {"1x4x3", 1, 4, 3}};

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t seed(unsigned linear_block) { return 0x5EED0000u | linear_block; }

KERNEL void shape_kernel(uint32_t* out, bool swapped) {
  const unsigned linear = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (threadIdx.x == 0) smem[0] = seed(linear);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    const dim3 idx = __clusterRelativeBlockIdx(), dim = __clusterDim(), cl = __clusterIdx(), grid = __clusterGridDimInClusters();
    const unsigned nx = (idx.x + 1) % dim.x, ny = idx.y, nz = (idx.z + 1) % dim.z;
    const unsigned to = swapped ? ny + dim.y * (nx + dim.x * nz) : nx + dim.x * (ny + dim.y * nz);
    const auto* peer = static_cast<const uint32_t*>(__cluster_map_shared_rank(smem, to));
    uint32_t* r = out + linear * kFields;
    r[0] = __clusterRelativeBlockRank();
    r[1] = idx.x, r[2] = idx.y, r[3] = idx.z;
    r[4] = cl.x, r[5] = cl.y, r[6] = cl.z;
    r[7] = dim.x, r[8] = dim.y, r[9] = dim.z;
    r[10] = grid.x, r[11] = grid.y, r[12] = grid.z;
    r[13] = __clusterSizeInBlocks();
    r[14] = *peer;
    r[15] = __cluster_query_shared_rank(peer);
  }
  __cluster_barrier_arrive();  // no block leaves while another may still read its memory
  __cluster_barrier_wait();
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<uint32_t> run(const Shape& s, bool swapped) {
  std::vector<uint32_t> out(2 * kRanks * kFields, 0);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = s.x, attr.val.clusterDim.y = s.y, attr.val.clusterDim.z = s.z;
  const cudaLaunchConfig_t cfg{dim3(2 * s.x, s.y, s.z), dim3(32), 16, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaFuncSetAttribute(shape_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "allow 12-block clusters");
  require(cudaLaunchKernelEx(&cfg, shape_kernel, d, swapped), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  emu::non_portable_clusters(shape_kernel, true);  // what cudaFuncSetAttribute(..., cudaFuncAttributeNonPortableClusterSizeAllowed, 1) sets
  if (cudaLaunchKernelEx(&cfg, shape_kernel, out.data(), swapped) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

}  // namespace

// --capture prints each block's record; --swapped computes ranks with x and y swapped.
int main(int argc, char** argv) {
  bool capture = false, swapped = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!swapped && std::strcmp(argv[i], "--swapped") == 0) swapped = true;
    else return 2;
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  unsigned moved = 0, fields = 0;
  for (const Shape& s : kShapes) {
    const std::vector<uint32_t> out = run(s, swapped);
    const unsigned gx = 2 * s.x;
    for (unsigned z = 0; z < s.z; ++z)
      for (unsigned y = 0; y < s.y; ++y)
        for (unsigned x = 0; x < gx; ++x) {
          const unsigned linear = x + gx * (y + s.y * z);
          const uint32_t* r = out.data() + linear * kFields;
          if (capture) {
            std::printf("BLOCK %s %s %u", swapped ? "swapped" : "boundary", s.name, linear);
            for (unsigned f = 0; f < kFields; ++f) std::printf(" %08x", r[f]);
            std::putchar('\n');
          }
          const unsigned ix = x % s.x, cx = x / s.x;
          const unsigned rank = ix + s.x * (y + s.y * z);
          const unsigned nx = (ix + 1) % s.x, nz = (z + 1) % s.z;
          const unsigned right = nx + s.x * (y + s.y * nz), used = swapped ? y + s.y * (nx + s.x * nz) : right;
          // The rank `used` names the block at these coordinates in the cluster.
          const unsigned ux = used % s.x, uy = used / s.x % s.y, uz = used / (s.x * s.y);
          const uint32_t want[kFields] = {rank, ix, y, z, cx, 0, 0, s.x, s.y, s.z, 2, 1, 1, kRanks,
                                          seed(cx * s.x + ux + gx * (uy + s.y * uz)), used};
          for (unsigned f = 0; f < kFields; ++f) {
            ++fields;
            if (r[f] != want[f]) {
              std::fprintf(stderr, "ERROR %s block %u field %u is %u, not %u\n", s.name, linear, f, r[f], want[f]);
              return 2;
            }
          }
          moved += used != right;
        }
  }
  if (swapped) {
    std::fprintf(stderr, "FAIL: %u of 96 peers moved with x and y swapped\n", moved);
    return moved ? 1 : 2;
  }
  std::printf("cluster_dsmem_shapes_12block: 6x2x1, 3x4x1, 2x3x2 and 1x4x3 clusters, 96 blocks, %u query and load fields\n", fields);
  return 0;
}
