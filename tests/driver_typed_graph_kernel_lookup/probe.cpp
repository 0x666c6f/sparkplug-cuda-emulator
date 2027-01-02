// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

using LegacyParams = CUDA_KERNEL_NODE_PARAMS_v1;
using Add = CUresult (CUDAAPI *)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const LegacyParams*);
using Get = CUresult (CUDAAPI *)(CUgraphNode, LegacyParams*);
using Set = CUresult (CUDAAPI *)(CUgraphNode, const LegacyParams*);
using ExecSet = CUresult (CUDAAPI *)(CUgraphExec, CUgraphNode, const LegacyParams*);

static void* lookup(const char* name, int version) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(name, &fn, version, 0, &detail);
  std::printf("lookup %s %d %d %d %d\n", name, version, status, detail, fn != nullptr);
  return fn;
}
static void check_get(Get get, const char* label, CUgraphNode node, CUfunction expected) {
  struct Output {
    LegacyParams data{};
    unsigned long long guard[2]{12345, 67890};
  } out;
  out.data.gridDimX = 77;
  const auto status = get(node, &out.data);
  std::printf("get %s %d %u %u %u %d %d\n", label, status, out.data.gridDimX,
              out.data.blockDimX, out.data.sharedMemBytes, out.data.func == expected,
              out.guard[0] == 12345 && out.guard[1] == 67890);
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  struct Symbol { const char* name; const char* alias; int first; };
  const Symbol symbols[] = {
    {"cuGraphAddKernelNode","cuGraphAddKernelNode_v2",10000},
    {"cuGraphKernelNodeGetParams","cuGraphKernelNodeGetParams_v2",10000},
    {"cuGraphKernelNodeSetParams","cuGraphKernelNodeSetParams_v2",10000},
    {"cuGraphExecKernelNodeSetParams","cuGraphExecKernelNodeSetParams_v2",10010},
  };
  void* old[4]{};
  bool callable = true;
  for (unsigned i = 0; i < 4; ++i) {
    const auto& sym = symbols[i];
    lookup(sym.name, sym.first - 1);
    old[i] = lookup(sym.name, sym.first);
    auto last = lookup(sym.name, 11999);
    auto modern = lookup(sym.name, 12000);
    auto current = lookup(sym.name, 13000);
    lookup(sym.alias, 13000);
    std::printf("identity %s %d %d %d\n", sym.name, old[i] == last,
                old[i] != modern, modern == current);
    callable = callable && old[i] && last && modern && old[i] != modern;
  }
  if (!callable) return 2;

  CUmodule module{};
  CUfunction fn{};
  CUgraph graph{};
  CUgraphNode node{}, empty{};
  static constexpr char ptx[] =
      ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry noop() { ret; }\n";
  if (cuModuleLoadData(&module, ptx) || cuModuleGetFunction(&fn, module, "noop") ||
      cuGraphCreate(&graph, 0) || cuGraphAddEmptyNode(&empty, graph, nullptr, 0)) return 3;
  const auto add = reinterpret_cast<Add>(old[0]);
  const auto get = reinterpret_cast<Get>(old[1]);
  const auto set = reinterpret_cast<Set>(old[2]);
  const auto exec_set = reinterpret_cast<ExecSet>(old[3]);
  LegacyParams params{fn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr};
  const auto added = add(&node, graph, &empty, 1, &params);
  std::printf("add %d %d\n", added, node != nullptr);
  if (!node) return 4;
  check_get(get, "added", node, fn);
  params.gridDimX = 2;
  params.blockDimX = 64;
  params.sharedMemBytes = 128;
  const auto updated = set(node, &params);
  std::printf("set %d\n", updated);
  check_get(get, "updated", node, fn);
  check_get(get, "not-kernel", empty, nullptr);
  const auto null_get = get(node, nullptr);
  std::printf("null get %d\n", null_get);
  const auto null_set = set(node, nullptr);
  std::printf("null set %d\n", null_set);
  CUgraphExec exec{};
  if (cuGraphInstantiate(&exec, graph, 0)) return 5;
  params.gridDimX = 3;
  const auto exec_updated = exec_set(exec, node, &params);
  std::printf("exec-set %d\n", exec_updated);
  check_get(get, "original-after-exec-set", node, fn);
  const auto exec_null = exec_set(exec, node, nullptr);
  std::printf("null exec-set %d\n", exec_null);
  CUgraphNode rejected{};
  const auto null_add = add(&rejected, graph, nullptr, 0, nullptr);
  std::printf("null add %d %d\n", null_add, rejected != nullptr);
  if (cuGraphExecDestroy(exec) || cuGraphDestroy(graph) || cuModuleUnload(module) ||
      cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 6;
}
