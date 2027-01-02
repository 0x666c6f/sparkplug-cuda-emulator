// SPDX-License-Identifier: Apache-2.0
// Shared by the cluster_dsmem_sample_* fixtures: one source for a GB10 (nvcc) and for the emulator (host compiler).
// On the emulator each case links cuda_emulator::races, so a missing barrier stops the launch as a race.
// launch() starts a kernel with a cluster shape, allowing non-portable sizes, and copies `out` back.
// On the emulator a kernel's `extern __shared__ T name[]` is a thread_local array of that name at namespace scope,
// which SAMPLE_SHARED declares and `region` registers; on a GB10 both are nothing.
#pragma once
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#include <cooperative_groups.h>
#include "launch_ex.h"
#include "device_names.h"
#include "shared_races.h"
#else
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define SAMPLE_SHARED(T, name) \
  inline void name##_region() {}
#else
#define SAMPLE_SHARED(T, name)                    \
  alignas(128) thread_local T name[16384];        \
  inline void name##_region() { emu::shared_region(name, sizeof name); }
#endif

namespace sample {

inline void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}

// Copies `in` to the device (if any), runs kernel(out, in, args...) and returns out.
template <class Out, class In, class... P, class... A>
std::vector<Out> launch(void (*region)(), void (*kernel)(Out*, const In*, P...), dim3 grid, dim3 cluster, unsigned threads, size_t smem,
                        size_t out_count, const std::vector<In>& in, A... args) {
  std::vector<Out> out(out_count);
  std::memset(out.data(), 0, out.size() * sizeof(Out));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster.x, attr.val.clusterDim.y = cluster.y, attr.val.clusterDim.z = cluster.z;
  const cudaLaunchConfig_t cfg{grid, dim3(threads), smem, nullptr, &attr, 1};
  const bool large = cluster.x * cluster.y * cluster.z > 8;
#ifdef __CUDACC__
  (void)region;
  Out* d_out = nullptr;
  In* d_in = nullptr;
  require(cudaMalloc(&d_out, out.size() * sizeof(Out)), "allocate");
  require(cudaMemset(d_out, 0, out.size() * sizeof(Out)), "clear");
  require(cudaMalloc(&d_in, in.size() * sizeof(In) + 1), "allocate input");
  if (!in.empty()) require(cudaMemcpy(d_in, in.data(), in.size() * sizeof(In), cudaMemcpyHostToDevice), "input");
  require(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, large), "cluster size");
  require(cudaLaunchKernelEx(&cfg, kernel, d_out, (const In*)d_in, args...), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d_out, out.size() * sizeof(Out), cudaMemcpyDeviceToHost), "read");
  cudaFree(d_out);
  cudaFree(d_in);
#else
  emu::blocks_together(cluster.x * cluster.y * cluster.z, region);
  region();
  require(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, large), "cluster size");
  if (cudaLaunchKernelEx(&cfg, kernel, out.data(), in.data(), args...) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

// On the emulator every case links the race checker: a run that checked no shared access proves nothing.
inline void checked() {
#ifndef __CUDACC__
  if (!emu::shared_accesses_checked()) {
    std::fputs("ERROR the race check saw no shared memory access\n", stderr);
    std::exit(2);
  }
#endif
}

inline void identify() {
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    std::exit(2);
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
}

}  // namespace sample
