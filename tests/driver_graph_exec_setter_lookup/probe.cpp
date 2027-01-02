// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

using Copy = CUresult (CUDAAPI *)(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);
using Set = CUresult (CUDAAPI *)(CUgraphExec, CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*, CUcontext);
using Host = CUresult (CUDAAPI *)(CUgraphExec, CUgraphNode, const CUDA_HOST_NODE_PARAMS*);
static int host_value;
static void CUDA_CB record(void* data) { host_value = *static_cast<int*>(data); }

static void* lookup(const char* symbol, int version) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(symbol, &fn, version, 0, &detail);
  std::printf("lookup %s %d %d %d %d\n", symbol, version, status, detail, fn != nullptr);
  return fn;
}
static void* boundary(const char* symbol) {
  lookup(symbol, 10009);
  lookup(symbol, 10010);
  lookup(symbol, 10019);
  auto first = lookup(symbol, 10020);
  auto latest = lookup(symbol, 13000);
  std::printf("identity %s %d\n", symbol, first == latest);
  return first;
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  const auto copy = reinterpret_cast<Copy>(boundary("cuGraphExecMemcpyNodeSetParams"));
  const auto set = reinterpret_cast<Set>(boundary("cuGraphExecMemsetNodeSetParams"));
  const auto host = reinterpret_cast<Host>(boundary("cuGraphExecHostNodeSetParams"));
  if (!copy || !set || !host) return 2;

  CUdeviceptr mem{};
  CUgraph graph{};
  CUgraphExec exec{};
  CUgraphNode copy_node{}, set_node{}, host_node{};
  unsigned words[4]{11, 29, 0, 0};
  int old_host = 17, new_host = 43;
  if (cuMemAlloc(&mem, sizeof(words)) || cuMemcpyHtoD(mem, words, sizeof(words)) ||
      cuGraphCreate(&graph, 0)) return 3;
  CUDA_MEMCPY3D copy_params{};
  copy_params.srcMemoryType = CU_MEMORYTYPE_DEVICE;
  copy_params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy_params.srcDevice = mem;
  copy_params.dstDevice = mem + 2 * sizeof(unsigned);
  copy_params.WidthInBytes = sizeof(unsigned);
  copy_params.Height = copy_params.Depth = 1;
  CUDA_MEMSET_NODE_PARAMS set_params{};
  set_params.dst = mem + 3 * sizeof(unsigned);
  set_params.value = 7;
  set_params.elementSize = sizeof(unsigned);
  set_params.width = set_params.height = 1;
  CUDA_HOST_NODE_PARAMS host_params{record, &old_host};
  if (cuGraphAddMemcpyNode(&copy_node, graph, nullptr, 0, &copy_params, ctx) ||
      cuGraphAddMemsetNode(&set_node, graph, nullptr, 0, &set_params, ctx) ||
      cuGraphAddHostNode(&host_node, graph, nullptr, 0, &host_params) ||
      cuGraphInstantiate(&exec, graph, 0)) return 4;
  if (cuGraphLaunch(exec, nullptr) || cuCtxSynchronize() ||
      cuMemcpyDtoH(words, mem, sizeof(words))) return 5;
  std::printf("before %u %u %d\n", words[2], words[3], host_value);
  copy_params.srcDevice = mem + sizeof(unsigned);
  set_params.value = 37;
  host_params.userData = &new_host;
  const auto c = copy(exec, copy_node, &copy_params, ctx);
  const auto m = set(exec, set_node, &set_params, ctx);
  const auto h = host(exec, host_node, &host_params);
  std::printf("setters %d %d %d\n", c, m, h);
  const auto invalid_copy = copy(exec, host_node, &copy_params, ctx);
  const auto invalid_set = set(exec, host_node, &set_params, ctx);
  const auto invalid_host = host(exec, copy_node, &host_params);
  std::printf("wrong node type %d %d %d\n", invalid_copy, invalid_set, invalid_host);
  if (cuGraphLaunch(exec, nullptr) || cuCtxSynchronize() ||
      cuMemcpyDtoH(words, mem, sizeof(words))) return 5;
  std::printf("after %u %u %d\n", words[2], words[3], host_value);
  if (cuGraphExecDestroy(exec) || cuGraphDestroy(graph) || cuMemFree(mem) ||
      cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 6;
}
