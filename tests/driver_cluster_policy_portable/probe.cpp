// SPDX-License-Identifier: Apache-2.0
// What the Driver API does with a cluster's scheduling policy and portable cluster size mode, under CUDA's own names:
// CUclusterSchedulingPolicy and CUlaunchAttributePortableClusterMode, CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE
// and the kernel-node names CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION and _CLUSTER_SCHEDULING_POLICY_PREFERENCE.
// The same file builds against CUDA's cuda.h for a GB10 and against the emulator's; both print the same lines.
#include <cuda.h>

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <type_traits>

namespace {
constexpr char kPtx[] = ".version 8.8\n.target sm_121\n.address_size 64\n"
                        ".visible .entry policy_probe() { ret; }\n";

// Values outside an enum go through memcpy, as a caller that passes a raw int does.
template <class E>
E raw(int v) {
  E e;
  static_assert(sizeof(E) == sizeof(int), "an int-sized enum");
  std::memcpy(&e, &v, sizeof v);
  return e;
}

int launch(CUfunction f, unsigned grid, int width, const CUlaunchAttribute* extra, unsigned extras) {
  CUlaunchAttribute attrs[3]{};
  unsigned n = 0;
  if (width > 0) {
    attrs[n].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attrs[n].value.clusterDim.x = static_cast<unsigned>(width);
    attrs[n].value.clusterDim.y = attrs[n].value.clusterDim.z = 1;
    ++n;
  }
  for (unsigned i = 0; i < extras; ++i) attrs[n++] = extra[i];
  CUlaunchConfig config{};
  config.gridDimX = grid;
  config.gridDimY = config.gridDimZ = 1;
  config.blockDimX = 32;
  config.blockDimY = config.blockDimZ = 1;
  config.attrs = attrs;
  config.numAttrs = n;
  return static_cast<int>(cuLaunchKernelEx(&config, f, nullptr, nullptr));
}
}  // namespace

int main() {
  CUdevice device{};
  CUcontext context{};
  CUmodule module{};
  CUfunction f{};
  const int steps[] = {
      int(cuInit(0)), int(cuDeviceGet(&device, 0)), int(cuDevicePrimaryCtxRetain(&context, device)),
      int(cuCtxSetCurrent(context)), int(cuModuleLoadData(&module, kPtx)),
      int(cuModuleGetFunction(&f, module, "policy_probe"))};
  for (int step : steps) {
    if (step != CUDA_SUCCESS) {
      std::fprintf(stderr, "could not load the probe: %d %d %d %d %d %d\n", steps[0], steps[1], steps[2], steps[3],
                   steps[4], steps[5]);
      return 3;
    }
  }

  // The names and their values.
  std::printf("value CU_CLUSTER_SCHEDULING_POLICY_DEFAULT %d\n", int(CU_CLUSTER_SCHEDULING_POLICY_DEFAULT));
  std::printf("value CU_CLUSTER_SCHEDULING_POLICY_SPREAD %d\n", int(CU_CLUSTER_SCHEDULING_POLICY_SPREAD));
  std::printf("value CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING %d\n", int(CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING));
  std::printf("value CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY %d\n",
              int(CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY));
  std::printf("value CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT %d\n", int(CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT));
  std::printf("value CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE %d\n",
              int(CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE));
  std::printf("value CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE %d\n",
              int(CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE));
  std::printf("value CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE %d\n", int(CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE));
  std::printf("value CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION %d\n", int(CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION));
  std::printf("value CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE %d\n",
              int(CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE));
  static_assert(std::is_same<decltype(CUlaunchAttributeValue{}.clusterSchedulingPolicyPreference),
                             CUclusterSchedulingPolicy>::value, "member type");
  static_assert(std::is_same<decltype(CUlaunchAttributeValue{}.portableClusterSizeMode),
                             CUlaunchAttributePortableClusterMode>::value, "member type");
  static_assert(std::is_same<CUclusterSchedulingPolicy, enum CUclusterSchedulingPolicy_enum>::value, "tag");
  static_assert(std::is_same<CUlaunchAttributePortableClusterMode, enum CUlaunchAttributePortableClusterMode_enum>::value,
                "tag");
  std::printf("size CUclusterSchedulingPolicy %zu CUlaunchAttributePortableClusterMode %zu CUlaunchAttributeValue %zu\n",
              sizeof(CUclusterSchedulingPolicy), sizeof(CUlaunchAttributePortableClusterMode), sizeof(CUlaunchAttributeValue));

  // The function attribute takes a CUclusterSchedulingPolicy.
  for (int v : {0, 1, 2, 3, 4, -1}) {
    const int set = cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, v);
    int got = 0x5a5a;
    const int get = cuFuncGetAttribute(&got, CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, f);
    std::printf("func policy %d set %d get %d value %d\n", v, set, get, got);
  }
  cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, CU_CLUSTER_SCHEDULING_POLICY_DEFAULT);

  // A launch with a scheduling policy, with and without a cluster.
  for (int width : {2, 0}) {
    for (int v : {0, 1, 2, 3, 4, -1}) {
      CUlaunchAttribute a{};
      a.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
      a.value.clusterSchedulingPolicyPreference = raw<CUclusterSchedulingPolicy>(v);
      const int l = launch(f, 4, width, &a, 1);
      std::printf("launch policy %d width %d launch %d sync %d\n", v, width, l, int(cuCtxSynchronize()));
    }
  }

  // A launch with a portable cluster size mode: a portable width (8), a non-portable one (16), none; with the
  // function's CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED off and on.
  for (int allowed : {0, 1}) {
    cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, allowed);
    for (int width : {8, 16, 0}) {
      for (int v : {0, 1, 2, 3, -1}) {
        CUlaunchAttribute a{};
        a.id = CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE;
        a.value.portableClusterSizeMode = raw<CUlaunchAttributePortableClusterMode>(v);
        const int l = launch(f, 16, width, &a, 1);
        std::printf("launch portable %d width %d allowed %d launch %d sync %d\n", v, width, allowed, l,
                    int(cuCtxSynchronize()));
      }
      const int l = launch(f, 16, width, nullptr, 0);
      std::printf("launch portable none width %d allowed %d launch %d sync %d\n", width, allowed, l, int(cuCtxSynchronize()));
    }
  }
  cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 0);

  // A kernel node with the cluster names.
  CUgraph graph{};
  CUgraphNode node{};
  CUDA_KERNEL_NODE_PARAMS params{};
  params.func = f;
  params.gridDimX = 4;
  params.gridDimY = params.gridDimZ = 1;
  params.blockDimX = 32;
  params.blockDimY = params.blockDimZ = 1;
  std::printf("graph create %d add %d\n", int(cuGraphCreate(&graph, 0)),
              int(cuGraphAddKernelNode(&node, graph, nullptr, 0, &params)));
  CUkernelNodeAttrValue dim{};
  dim.clusterDim.x = 2;
  dim.clusterDim.y = dim.clusterDim.z = 1;
  const int sd = cuGraphKernelNodeSetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION, &dim);
  CUkernelNodeAttrValue got{};
  std::memset(&got, 0x5a, sizeof got);
  const int gd = cuGraphKernelNodeGetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_DIMENSION, &got);
  std::printf("node cluster dim set %d get %d value %u %u %u\n", sd, gd, got.clusterDim.x, got.clusterDim.y,
              got.clusterDim.z);
  for (int v : {1, 2, 3, 0}) {
    CUkernelNodeAttrValue p{};
    p.clusterSchedulingPolicyPreference = raw<CUclusterSchedulingPolicy>(v);
    const int sp = cuGraphKernelNodeSetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, &p);
    std::memset(&got, 0x5a, sizeof got);
    const int gp = cuGraphKernelNodeGetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE, &got);
    std::printf("node policy %d set %d get %d value %d\n", v, sp, gp, int(got.clusterSchedulingPolicyPreference));
  }
  // Not launched: the emulator does not run kernel nodes of a graph yet (EMU-GRAPH-KERNEL-NODE-EXEC-01).
  std::printf("graph destroy %d\n", int(cuGraphDestroy(graph)));
  return cuModuleUnload(module) == CUDA_SUCCESS && cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS ? 0 : 5;
}
