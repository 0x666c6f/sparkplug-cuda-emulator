// SPDX-License-Identifier: Apache-2.0
// The preferred cluster dimension through the Driver API: cuLaunchKernelEx, cuOccupancyMaxPotentialClusterSize
// and cuOccupancyMaxActiveClusters with CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION (11), with and without
// CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, for an empty kernel of a PTX module and the same kernel with the
// non-portable attribute. Unchanged source: nvcc (or g++ with the toolkit) on a GB10, g++ against the emulator.
// Each line: the case, then launch=status,sync potential=status,value active=status,value (-99: untouched).
#include <cuda.h>

#include <cstdio>
#include <cstring>

static const char* kPtx =
    ".version 8.0\n.target sm_90\n.address_size 64\n"
    ".visible .entry noop_kern()\n{\n    ret;\n}\n"
    ".visible .entry wide_kern()\n{\n    ret;\n}\n";

struct Dim { unsigned x, y, z; };
struct Case {
  const char* name;
  bool wide;
  Dim grid;
  Dim cluster;    // x == ~0u: no cluster attribute
  Dim preferred;  // x == ~0u: no preferred attribute
  bool preferred_first;
};

constexpr unsigned N = ~0u;
static const Case cases[] = {
    {"none", false, {8, 1, 1}, {N, 0, 0}, {N, 0, 0}, false},
    {"cluster-2", false, {8, 1, 1}, {2, 1, 1}, {N, 0, 0}, false},
    {"preferred-4-alone", false, {8, 1, 1}, {N, 0, 0}, {4, 1, 1}, false},
    {"cluster-2-preferred-4", false, {8, 1, 1}, {2, 1, 1}, {4, 1, 1}, false},
    {"preferred-4-cluster-2", false, {8, 1, 1}, {2, 1, 1}, {4, 1, 1}, true},
    {"cluster-2-preferred-2", false, {8, 1, 1}, {2, 1, 1}, {2, 1, 1}, false},
    {"cluster-2-preferred-3", false, {12, 1, 1}, {2, 1, 1}, {3, 1, 1}, false},
    {"cluster-2-preferred-6-grid-12", false, {12, 1, 1}, {2, 1, 1}, {6, 1, 1}, false},
    {"cluster-2-preferred-4-grid-6", false, {6, 1, 1}, {2, 1, 1}, {4, 1, 1}, false},
    {"cluster-4-preferred-2", false, {8, 1, 1}, {4, 1, 1}, {2, 1, 1}, false},
    {"cluster-2-preferred-8", false, {16, 1, 1}, {2, 1, 1}, {8, 1, 1}, false},
    {"cluster-2-preferred-16", false, {32, 1, 1}, {2, 1, 1}, {16, 1, 1}, false},
    {"wide-cluster-2-preferred-12", true, {24, 1, 1}, {2, 1, 1}, {12, 1, 1}, false},
    {"wide-cluster-4-preferred-16", true, {32, 1, 1}, {4, 1, 1}, {16, 1, 1}, false},
    {"cluster-2x1-preferred-2x2", false, {8, 4, 1}, {2, 1, 1}, {2, 2, 1}, false},
    {"cluster-2x2-preferred-4x2", false, {8, 4, 1}, {2, 2, 1}, {4, 2, 1}, false},
    {"cluster-1x2-preferred-2x2", false, {8, 4, 1}, {1, 2, 1}, {2, 2, 1}, false},
    {"cluster-2-preferred-4x1x2", false, {8, 2, 2}, {2, 1, 1}, {4, 1, 2}, false},
    {"cluster-2-preferred-0", false, {8, 1, 1}, {2, 1, 1}, {0, 1, 1}, false},
    {"cluster-2-preferred-4x0", false, {8, 1, 1}, {2, 1, 1}, {4, 0, 1}, false},
};

int main() {
  if (cuInit(0)) return 2;
  CUdevice dev = 0;
  CUcontext ctx = nullptr;
  char name[256] = {};
  int major = 0, minor = 0;
  if (cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) || cuCtxSetCurrent(ctx)) return 2;
  cuDeviceGetName(name, sizeof name, dev);
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  if (major != 12 || minor != 1 || !std::strstr(name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  CUmodule mod = nullptr;
  CUfunction plain = nullptr, wide = nullptr;
  if (cuModuleLoadData(&mod, kPtx) || cuModuleGetFunction(&plain, mod, "noop_kern") || cuModuleGetFunction(&wide, mod, "wide_kern"))
    return 2;
  std::printf("set-nonportable %d\n", int(cuFuncSetAttribute(wide, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)));
  for (const Case& c : cases) {
    CUlaunchAttribute attrs[2] = {};
    unsigned n = 0;
    CUlaunchAttribute cl{}, pr{};
    cl.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    cl.value.clusterDim.x = c.cluster.x, cl.value.clusterDim.y = c.cluster.y, cl.value.clusterDim.z = c.cluster.z;
    pr.id = CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION;
    pr.value.preferredClusterDim.x = c.preferred.x, pr.value.preferredClusterDim.y = c.preferred.y, pr.value.preferredClusterDim.z = c.preferred.z;
    if (c.preferred_first && c.preferred.x != N) attrs[n++] = pr;
    if (c.cluster.x != N) attrs[n++] = cl;
    if (!c.preferred_first && c.preferred.x != N) attrs[n++] = pr;
    CUlaunchConfig cfg{};
    cfg.gridDimX = c.grid.x, cfg.gridDimY = c.grid.y, cfg.gridDimZ = c.grid.z;
    cfg.blockDimX = 32, cfg.blockDimY = 1, cfg.blockDimZ = 1;
    cfg.attrs = attrs, cfg.numAttrs = n;
    CUfunction f = c.wide ? wide : plain;
    int pot = -99, act = -99;
    const int sp = cuOccupancyMaxPotentialClusterSize(&pot, f, &cfg);
    const int sa = cuOccupancyMaxActiveClusters(&act, f, &cfg);
    const int sl = cuLaunchKernelEx(&cfg, f, nullptr, nullptr);
    const int ss = cuCtxSynchronize();
    std::printf("CASE %s launch=%d,%d potential=%d,%d active=%d,%d\n", c.name, sl, ss, sp, pot, sa, act);
  }
  cuModuleUnload(mod);
  return 0;
}
