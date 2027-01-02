// SPDX-License-Identifier: Apache-2.0
// cudaOccupancyMaxPotentialClusterSize and cudaOccupancyMaxActiveClusters with a cluster scheduling policy of every
// kind, CUDA's three and values it does not define, alone and after a cluster attribute, and with launch attribute
// numbers that CUDA 13.5 does not define (15, 19, 99). One source: nvcc builds it for a GB10, the host compiler for the
// emulator. Each query prints its status, the last error after it, and its output (-99: untouched).
//   check                print the lines
//   check --wrong-policy the control: policy 3 is given as 2, which the comparison with the GB10 has to find
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "device_names.h"
#include "last_error.h"
#else
#include <cuda_runtime.h>
#endif

#include <cstdio>
#include <cstring>

__global__ void k_plain(int* p) { if (p) p[threadIdx.x] = 0; }
__global__ void __cluster_dims__(2, 1, 1) k_fixed(int* p) { if (p) p[threadIdx.x] = 0; }

using Kernel = void (*)(int*);

void query(const char* what, Kernel k, const cudaLaunchAttribute* a, unsigned n) {
  const cudaLaunchConfig_t cfg{dim3(4), dim3(32), 0, nullptr, const_cast<cudaLaunchAttribute*>(a), n};
  int pot = -99, act = -99;
  const int sp = cudaOccupancyMaxPotentialClusterSize(&pot, k, &cfg);
  const int lp = cudaGetLastError();
  const int sa = cudaOccupancyMaxActiveClusters(&act, k, &cfg);
  const int la = cudaGetLastError();
  std::printf("%s pot=%d,%d,%d act=%d,%d,%d\n", what, sp, lp, pot, sa, la, act);
}

int main(int argc, char** argv) {
  const bool wrong = argc == 2 && std::strcmp(argv[1], "--wrong-policy") == 0;
  if (argc > 2 || (argc == 2 && !wrong)) return 2;
#ifdef __CUDACC__
  cudaDeviceProp d{};
  if (cudaGetDeviceProperties(&d, 0) != cudaSuccess || d.major != 12 || d.minor != 1 || !std::strstr(d.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
#endif
  const struct { const char* name; Kernel k; } kernels[] = {{"plain", k_plain}, {"fixed", k_fixed}};
  const unsigned policies[] = {0u, 1u, 2u, 3u, 4u, 7u, 255u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
  char what[96];
  for (const auto& kern : kernels) {
    for (unsigned p : policies) {
      cudaLaunchAttribute a[2]{};
      a[0].id = cudaLaunchAttributeClusterDimension;
      a[0].val.clusterDim.x = 2, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
      a[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      a[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicy(wrong && p == 3u ? 2u : p);
      std::snprintf(what, sizeof what, "%s cluster-2 policy-%u", kern.name, p);
      query(what, kern.k, a, 2);
      std::snprintf(what, sizeof what, "%s policy-%u", kern.name, p);
      query(what, kern.k, a + 1, 1);
      std::snprintf(what, sizeof what, "%s policy-%u cluster-2", kern.name, p);
      const cudaLaunchAttribute b[2] = {a[1], a[0]};
      query(what, kern.k, b, 2);
    }
    for (int id : {15, 19, 99}) {
      cudaLaunchAttribute a[2]{};
      a[0].id = cudaLaunchAttributeClusterDimension;
      a[0].val.clusterDim.x = 2, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
      a[1].id = cudaLaunchAttributeID(id);
      std::snprintf(what, sizeof what, "%s cluster-2 attribute-%d", kern.name, id);
      query(what, kern.k, a, 2);
      std::snprintf(what, sizeof what, "%s attribute-%d", kern.name, id);
      query(what, kern.k, a + 1, 1);
    }
  }
  return 0;
}
