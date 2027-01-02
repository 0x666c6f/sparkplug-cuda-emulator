// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <sstream>
#include <string>

#define check(call) check_at((call), __LINE__)
static void check_at(int rc, int line) {
  if (rc != 0) {
    std::printf("setup failed at line %d: %d\n", line, rc);
    std::fflush(stdout);
    std::_Exit(2);
  }
}

static CUcontext context;

static CUdevice start() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  check(cuDevicePrimaryCtxRetain(&context, dev));
  check(cuCtxSetCurrent(context));
  return dev;
}

static const char* const kScenarios =
#include "scenarios.inc"
    ;

static CUstream stream;
static CUdeviceptr target, plain;

struct Graph {
  CUgraph handle = nullptr;
  CUgraphNode set = nullptr, copy = nullptr, first = nullptr;
};

static CUdeviceptr add_memory(Graph& g, size_t size) {
  CUDA_MEM_ALLOC_NODE_PARAMS p{};
  p.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.bytesize = size;
  CUgraphNode node;
  check(cuGraphAddMemAllocNode(&node, g.handle, g.first ? &g.first : nullptr, g.first ? 1 : 0, &p));
  g.first = node;
  return p.dptr;
}

static void add_work(Graph& g, CUdeviceptr memory) {
  CUDA_MEMSET_NODE_PARAMS set{};
  set.dst = memory, set.value = 5, set.elementSize = 1, set.width = 64, set.height = 1;
  check(cuGraphAddMemsetNode(&g.set, g.handle, &g.first, 1, &set, context));
  CUDA_MEMCPY3D copy{};
  copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  copy.srcDevice = memory, copy.dstDevice = target;
  copy.WidthInBytes = 16, copy.Height = copy.Depth = 1;
  check(cuGraphAddMemcpyNode(&g.copy, g.handle, &g.set, 1, &copy, context));
}

static int byte_at(CUdeviceptr q) {
  unsigned char byte = 0;
  check(cuMemcpyDtoH(&byte, q, 1));
  return byte;
}

static void scenario(std::istringstream line) {
  std::string name, step;
  line >> name;
  std::map<int, Graph> graphs;
  std::map<int, CUgraphExec> execs;
  std::map<int, CUdeviceptr> memory;
  check(cuMemsetD8(target, 0, 64));
  while (line >> step) {
    const size_t digits = step.find_first_of("0123456789");
    std::string op = step.substr(0, digits);
    int x = 0, y = 0;
    if (digits != std::string::npos) std::sscanf(step.c_str() + digits, "%d:%d", &x, &y);
    int rc = 0;
    std::string more;
    CUgraphNode node;
    CUgraph other = nullptr;
    if (op == "graph" || op == "two" || op == "empty") {
      Graph& g = graphs[x];
      check(cuGraphCreate(&g.handle, 0));
      if (op != "empty") memory[x] = add_memory(g, 4096);
      if (op == "two") memory[x + 8] = add_memory(g, 100);
      if (op != "empty") add_work(g, memory[x]);
    } else if (op == "record" || op == "record_free") {
      check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
      check(cuMemAllocAsync(&memory[x], 4096, stream));
      check(cuMemsetD8Async(memory[x], 5, 64, stream));
      check(cuMemcpyAsync(target, memory[x], 16, stream));
      if (op == "record_free") {
        rc = cuMemFreeAsync(memory[x], stream);
        more = " again " + std::to_string(cuMemFreeAsync(memory[x], stream));
        more += " plain " + std::to_string(cuMemFreeAsync(plain, stream));
      }
      check(cuStreamEndCapture(stream, &graphs[x].handle));
    } else if (op == "free_node") {
      Graph& g = graphs[x];
      rc = cuGraphAddMemFreeNode(&node, g.handle, g.copy ? &g.copy : nullptr, g.copy ? 1 : 0, memory[y]);
      if (rc == 0 && !g.set) g.set = node;
    } else if (op == "free_plain") {
      rc = cuGraphAddMemFreeNode(&node, graphs[x].handle, &graphs[x].copy, 1, plain);
    } else if (op == "free_inner") {
      rc = cuGraphAddMemFreeNode(&node, graphs[x].handle, &graphs[x].copy, 1, memory[y] + 64);
    } else if (op == "free_null") {
      rc = cuGraphAddMemFreeNode(&node, graphs[x].handle, &graphs[x].copy, 1, 0);
    } else if (op == "exec" || op == "auto") {
      CUgraphExec exec = nullptr;
      rc = cuGraphInstantiate(&exec, graphs[y].handle, op == "auto" ? CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH : 0);
      if (rc == 0) execs[x] = exec;
    } else if (op == "launch") {
      rc = cuGraphLaunch(execs[x], stream);
      check(cuStreamSynchronize(stream));
    } else if (op == "free") {
      rc = cuMemFree(memory[x]);
    } else if (op == "free_async") {
      rc = cuMemFreeAsync(memory[x], stream);
      check(cuStreamSynchronize(stream));
    } else if (op == "size") {
      CUdeviceptr start;
      size_t size;
      rc = cuMemGetAddressRange(&start, &size, memory[x]);
      rc = rc ? -rc : static_cast<int>(size);
    } else if (op == "read") {
      rc = byte_at(memory[x]);
    } else if (op == "value") {
      rc = byte_at(target);
    } else if (op == "zero") {
      check(cuMemsetD8(target, 0, 64));
    } else if (op == "used") {
      cuuint64_t used;
      check(cuDeviceGraphMemTrim(0));
      check(cuDeviceGetGraphMemAttribute(0, CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, &used));
      rc = used != 0;
    } else if (op == "drop_graph") {
      rc = cuGraphDestroy(graphs[x].handle);
      graphs.erase(x);
    } else if (op == "drop_exec") {
      rc = cuGraphExecDestroy(execs[x]);
      execs.erase(x);
    } else if (op == "clone") {
      rc = cuGraphClone(&other, graphs[x].handle);
    } else if (op == "child") {
      check(cuGraphCreate(&other, 0));
      rc = cuGraphAddChildGraphNode(&node, other, nullptr, 0, graphs[x].handle);
      check(cuGraphDestroy(other));
    } else if (op == "drop_node") {
      rc = cuGraphDestroyNode(graphs[x].set);
    } else if (op == "drop_edge") {
      rc = cuGraphRemoveDependencies(graphs[x].handle, &graphs[x].set, &graphs[x].copy, nullptr, 1);
    } else {
      std::printf("unknown step %s\n", step.c_str());
      std::_Exit(2);
    }
    std::printf("%s %s %d%s\n", name.c_str(), step.c_str(), rc, more.c_str());
    std::fflush(stdout);
  }
  for (const auto& kv : execs) check(cuGraphExecDestroy(kv.second));
  for (const auto& kv : graphs) check(cuGraphDestroy(kv.second.handle));
}

int main() {
  const CUdevice dev = start();
  check(cuMemAlloc(&target, 4096));
  check(cuMemAlloc(&plain, 4096));
  check(cuStreamCreate(&stream, 0));
  std::istringstream lines(kScenarios);
  for (std::string line; std::getline(lines, line);) scenario(std::istringstream(line));
  check(cuStreamDestroy(stream));
  check(cuMemFree(target));
  check(cuMemFree(plain));
  check(cuDevicePrimaryCtxRelease(dev));
}
