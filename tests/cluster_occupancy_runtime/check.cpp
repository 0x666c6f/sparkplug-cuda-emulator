// SPDX-License-Identifier: Apache-2.0
// cudaOccupancyMaxPotentialClusterSize and cudaOccupancyMaxActiveClusters, the calls of CUDA's cluster samples, over
// block sizes, dynamic shared memory with and without the opt-in, cluster shapes, the non-portable attribute,
// __cluster_dims__, the launch attributes and invalid configurations. One source: nvcc builds it for a GB10, the host
// compiler for the emulator. Each query prints its status, the last error after it, and its output (-99: untouched).
//   check                 print the lines
//   check --null-config   one query each without a configuration
//   check --counted       a configuration that counts attributes and gives none
//   check --null-output   a null output to each query
// The GB10 driver dereferences a null configuration and the process crashes; the emulator refuses it instead.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "device_names.h"
#include "last_error.h"
thread_local int s[1];  // the kernels' extern __shared__ array: the queries run no kernel
#else
#include <cuda_runtime.h>
#endif

#include <cstdio>
#include <cstring>

__global__ void k_plain(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_wide(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_big(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void k_bigwide(int* p) { extern __shared__ int s[]; if (p) p[threadIdx.x] = s[threadIdx.x]; }
__global__ void __cluster_dims__(2, 1, 1) k_fixed(int* p) { if (p) p[threadIdx.x] = 0; }
__global__ void __cluster_dims__(2, 2, 2) k_fixed8(int* p) { if (p) p[threadIdx.x] = 0; }

using Kernel = void (*)(int*);

void allow_wide(Kernel k) {
#ifdef __CUDACC__
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
#else
  emu::non_portable_clusters(k, true);  // what the line above sets on a GB10
#endif
}

void query(const char* what, Kernel k, const cudaLaunchConfig_t* cfg) {
  int pot = -99, act = -99;
  const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, k, cfg);
  const int lp = cudaGetLastError();
  const int sa = cudaOccupancyMaxActiveClusters(&act, k, cfg);
  const int la = cudaGetLastError();
  std::printf("%s pot=%d,%d,%d act=%d,%d,%d\n", what, sp, lp, pot, sa, la, act);
}

cudaLaunchAttribute cluster_attr(dim3 c) {
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = c.x, a.val.clusterDim.y = c.y, a.val.clusterDim.z = c.z;
  return a;
}

int main(int argc, char** argv) {
  const char* mode = argc == 2 ? argv[1] : "";
  const bool null_output = std::strcmp(mode, "--null-output") == 0, null_config = std::strcmp(mode, "--null-config") == 0,
             counted = std::strcmp(mode, "--counted") == 0;
  if (argc > 2 || (argc == 2 && !null_output && !null_config && !counted)) return 2;
#ifdef __CUDACC__
  cudaDeviceProp d{};
  if (cudaGetDeviceProperties(&d, 0) != cudaSuccess || d.major != 12 || d.minor != 1 || !std::strstr(d.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
#endif
  allow_wide(k_wide);
  allow_wide(k_bigwide);
  for (Kernel k : {k_big, k_bigwide}) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
  std::printf("opt-in last=%d\n", int(cudaGetLastError()));
  if (null_output) {
    const cudaLaunchAttribute a = cluster_attr(dim3(2, 1, 1));
    const cudaLaunchConfig_t cfg{dim3(4), dim3(32), 0, nullptr, const_cast<cudaLaunchAttribute*>(&a), 1};
    const int sa = cudaOccupancyMaxActiveClusters(nullptr, k_plain, &cfg);
    std::printf("EDGE plain null-output act=%d,%d\n", sa, int(cudaGetLastError()));
    std::fflush(stdout);
    const int sp = cudaOccupancyMaxPotentialClusterSize(nullptr, k_plain, &cfg);
    std::printf("EDGE plain null-output pot=%d,%d\n", sp, int(cudaGetLastError()));
    return 0;
  }
  if (null_config) {
    int v = -99;
    const int s = cudaOccupancyMaxPotentialClusterSize(&v, k_plain, nullptr);
    const int l = cudaGetLastError();
    int w = -99;
    const int s2 = cudaOccupancyMaxActiveClusters(&w, k_plain, nullptr);
    std::printf("EDGE plain null-config pot=%d,%d,%d act=%d,%d,%d\n", s, l, v, s2, int(cudaGetLastError()), w);
    return 0;
  }
  if (counted) {
    const cudaLaunchConfig_t cfg{dim3(4), dim3(32), 0, nullptr, nullptr, 1};
    query("EDGE plain attributes-counted-not-given", k_plain, &cfg);
    return 0;
  }

  const struct { const char* name; Kernel k; } kernels[] = {{"plain", k_plain}, {"wide", k_wide}, {"big", k_big}, {"bigwide", k_bigwide}};
  const int threads[] = {32, 96, 256, 512, 768, 769, 800, 1024};
  const int smem[] = {0, 16384, 33792, 33793, 49152, 49153, 50176, 99328, 101376, 101377};
  const dim3 shapes[] = {dim3(1, 1, 1), dim3(2, 1, 1), dim3(3, 1, 1), dim3(4, 1, 1), dim3(5, 1, 1), dim3(7, 1, 1),
                         dim3(8, 1, 1), dim3(9, 1, 1), dim3(11, 1, 1), dim3(12, 1, 1), dim3(13, 1, 1), dim3(16, 1, 1),
                         dim3(2, 2, 2), dim3(1, 3, 2), dim3(3, 4, 1), dim3(2, 3, 2)};
  for (const auto& kern : kernels)
    for (int t : threads)
      for (int b : smem) {
        std::printf("OCC %s t=%d smem=%d", kern.name, t, b);
        for (const dim3 c : shapes) {
          const cudaLaunchAttribute a = cluster_attr(c);
          const cudaLaunchConfig_t cfg{dim3(c.x * 4, c.y, c.z), dim3(t), size_t(b), nullptr, const_cast<cudaLaunchAttribute*>(&a), 1};
          int pot = -99, act = -99;
          const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, kern.k, &cfg);
          const int lp = cudaGetLastError();
          const int sa = cudaOccupancyMaxActiveClusters(&act, kern.k, &cfg);
          const int la = cudaGetLastError();
          if (sp || lp || sa || la) std::printf(" %d.%d.%d/%d.%d.%d", sp, lp, pot, sa, la, act);
          else std::printf(" %d/%d", pot, act);
        }
        std::putchar('\n');
      }

  // Configurations other than a cluster attribute on a grid of whole clusters.
  char what[96];
  for (const auto& kern : kernels)
    for (int t : {32, 1024}) {
      const cudaLaunchConfig_t none{dim3(6), dim3(t), 0, nullptr, nullptr, 0};
      std::snprintf(what, sizeof what, "EDGE %s t=%d no-attribute", kern.name, t);
      query(what, kern.k, &none);
    }
  const struct { const char* name; dim3 grid, cluster, block; } geometry[] = {
      {"grid-3-cluster-2", dim3(3), dim3(2, 1, 1), dim3(32)},
      {"grid-6x3-cluster-2x2", dim3(6, 3), dim3(2, 2, 1), dim3(32)},
      {"grid-4x4x3-cluster-2x2x2", dim3(4, 4, 3), dim3(2, 2, 2), dim3(32)},
      {"cluster-0", dim3(4), dim3(0, 1, 1), dim3(32)},
      {"cluster-2x0", dim3(4, 2), dim3(2, 0, 1), dim3(32)},
      {"cluster-1x1x0", dim3(4), dim3(1, 1, 0), dim3(32)},
      {"threads-0", dim3(4), dim3(2, 1, 1), dim3(0)},
      {"threads-1025", dim3(4), dim3(2, 1, 1), dim3(1025)},
      {"block-32x32x2", dim3(4), dim3(2, 1, 1), dim3(32, 32, 2)},
      {"block-16x16x4", dim3(4), dim3(2, 1, 1), dim3(16, 16, 4)},
      {"block-1x1x64", dim3(4), dim3(2, 1, 1), dim3(1, 1, 64)},
      {"block-1x1x65", dim3(4), dim3(2, 1, 1), dim3(1, 1, 65)},
      {"grid-0", dim3(0), dim3(2, 1, 1), dim3(32)},
  };
  for (const auto& g : geometry)
    for (const auto& kern : kernels) {
      const cudaLaunchAttribute a = cluster_attr(g.cluster);
      const cudaLaunchConfig_t cfg{g.grid, g.block, 0, nullptr, const_cast<cudaLaunchAttribute*>(&a), 1};
      std::snprintf(what, sizeof what, "EDGE %s %s", kern.name, g.name);
      query(what, kern.k, &cfg);
    }
  // __cluster_dims__ kernels: no attribute, the same shape, another shape.
  const struct { const char* name; Kernel k; dim3 grid; int width; } fixed[] = {
      {"fixed", k_fixed, dim3(4), 0}, {"fixed", k_fixed, dim3(4), 2}, {"fixed", k_fixed, dim3(4), 4}, {"fixed", k_fixed, dim3(3), 0},
      {"fixed8", k_fixed8, dim3(4, 2, 2), 0}, {"fixed8", k_fixed8, dim3(4, 2, 2), 8}, {"fixed8", k_fixed8, dim3(4, 2, 3), 0}};
  for (const auto& f : fixed) {
    cudaLaunchAttribute a = cluster_attr(f.width == 8 ? dim3(2, 2, 2) : dim3(f.width, 1, 1));
    const cudaLaunchConfig_t cfg{f.grid, dim3(32), 0, nullptr, &a, f.width ? 1u : 0u};
    std::snprintf(what, sizeof what, "EDGE %s grid=%u,%u,%u width=%d", f.name, f.grid.x, f.grid.y, f.grid.z, f.width);
    query(what, f.k, &cfg);
  }
  {  // As the Programming Guide asks: the kernel as (void *).
    cudaLaunchAttribute a = cluster_attr(dim3(4, 1, 1));
    const cudaLaunchConfig_t cfg{dim3(8), dim3(128), 0, nullptr, &a, 1};
    int pot = -99, act = -99;
    const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, (void*)k_wide, &cfg);
    const int sa = cudaOccupancyMaxActiveClusters(&act, (void*)k_wide, &cfg);
    std::printf("EDGE wide void-pointer pot=%d,%d act=%d,%d last=%d\n", sp, pot, sa, act, int(cudaGetLastError()));
  }
  // Other launch attributes beside a cluster of 2 (or alone).
  for (int which = 0; which < 9; ++which) {
    cudaLaunchAttribute a[2] = {cluster_attr(dim3(2, 1, 1)), {}};
    const char* name = "";
    switch (which) {
      case 0: a[1].id = cudaLaunchAttributePortableClusterSizeMode, a[1].val.portableClusterSizeMode = cudaLaunchPortableClusterModeDefault, name = "mode-0"; break;
      case 1: a[1].id = cudaLaunchAttributePortableClusterSizeMode, a[1].val.portableClusterSizeMode = cudaLaunchPortableClusterModeRequirePortable, name = "mode-1"; break;
      case 2: a[1].id = cudaLaunchAttributePortableClusterSizeMode, a[1].val.portableClusterSizeMode = cudaLaunchPortableClusterModeAllowNonPortable, name = "mode-2"; break;
      case 3: a[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference, a[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread, name = "policy-spread"; break;
      case 4: a[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference, a[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing, name = "policy-balance"; break;
      case 5: a[1].id = cudaLaunchAttributePriority, a[1].val.priority = 0, name = "priority"; break;
      case 6: a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization, a[1].val.programmaticStreamSerializationAllowed = 1, name = "serialization"; break;
      case 7: a[1].id = cudaLaunchAttributePreferredClusterDimension, a[1].val.preferredClusterDim.x = 4, a[1].val.preferredClusterDim.y = 1, a[1].val.preferredClusterDim.z = 1, name = "preferred-4"; break;
      case 8: a[1] = cluster_attr(dim3(4, 1, 1)), name = "cluster-twice-2-4"; break;
    }
    const cudaLaunchConfig_t cfg{dim3(8), dim3(32), 0, nullptr, a, 2};
    std::snprintf(what, sizeof what, "EDGE plain cluster-2 %s", name);
    query(what, k_plain, &cfg);
    const cudaLaunchConfig_t alone{dim3(8), dim3(32), 0, nullptr, a + 1, 1};
    std::snprintf(what, sizeof what, "EDGE plain %s", name);
    query(what, k_plain, &alone);
  }
  return 0;
}
