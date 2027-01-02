// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define NEED(call) do { const int r_ = static_cast<int>(call); if (r_) { std::printf("setup line %d gave %d\n", __LINE__, r_); std::fflush(stdout); std::_Exit(2); } } while (0)

constexpr size_t kBytes = 4096;
static CUcontext ctx;
static CUstream stream;
static CUdeviceptr dst, src;

static void fill() {
  unsigned char bytes[kBytes];
  for (size_t i = 0; i < kBytes; ++i) bytes[i] = static_cast<unsigned char>(i * 7 + 1);
  NEED(cuMemcpyHtoD(src, bytes, kBytes));
  NEED(cuMemsetD8(dst, 0, kBytes));
}

static unsigned digest() {
  unsigned char bytes[kBytes];
  NEED(cuMemcpyDtoH(bytes, dst, kBytes));
  unsigned h = 2166136261u;
  for (unsigned char c : bytes) h = (h ^ c) * 16777619u;
  return h;
}

// one side: type, offset in the buffer or -1 for null, x, y, z, pitch, height
struct Side { int type; long at; size_t x, y, z, pitch, height; };

static CUDA_MEMCPY3D copy(const Side& from, const Side& to, size_t w, size_t h, size_t d) {
  CUDA_MEMCPY3D c{};
  c.srcMemoryType = static_cast<CUmemorytype>(from.type);
  const CUdeviceptr a = from.at < 0 ? 0 : src + static_cast<CUdeviceptr>(from.at), b = to.at < 0 ? 0 : dst + static_cast<CUdeviceptr>(to.at);
  if (from.type == CU_MEMORYTYPE_HOST) c.srcHost = reinterpret_cast<void*>(a); else c.srcDevice = a;
  c.srcXInBytes = from.x; c.srcY = from.y; c.srcZ = from.z; c.srcPitch = from.pitch; c.srcHeight = from.height;
  c.dstMemoryType = static_cast<CUmemorytype>(to.type);
  if (to.type == CU_MEMORYTYPE_HOST) c.dstHost = reinterpret_cast<void*>(b); else c.dstDevice = b;
  c.dstXInBytes = to.x; c.dstY = to.y; c.dstZ = to.z; c.dstPitch = to.pitch; c.dstHeight = to.height;
  c.WidthInBytes = w; c.Height = h; c.Depth = d;
  return c;
}

static const CUgraphNode kUntouched = reinterpret_cast<CUgraphNode>(static_cast<uintptr_t>(0x1230));

static int code(int r) { return r; }

// Runs a graph and prints how that went and the memory after it
static void run(CUgraph graph) {
  CUgraphExec exec;
  fill();
  NEED(cuGraphInstantiate(&exec, graph, 0));
  const int launch = static_cast<int>(cuGraphLaunch(exec, stream));
  NEED(cuStreamSynchronize(stream));
  std::printf(" launch %d %08x", launch, digest());
  NEED(cuGraphExecDestroy(exec));
}

// A new node, and a change of a node that is there. A refusal leaves the output and the old parameters alone.
template <class Add, class Change, class Kept>
static void both(const char* how, bool launch, Add add, Change change, Kept kept) {
  CUgraph graph, other;
  CUgraphNode node = kUntouched;
  NEED(cuGraphCreate(&graph, 0));
  NEED(cuGraphCreate(&other, 0));
  const int r = code(add(&node, graph));
  size_t nodes = 0;
  NEED(cuGraphGetNodes(graph, nullptr, &nodes));
  std::printf(" %s %d %s nodes %zu", how, r, node == kUntouched ? "untouched" : "written", nodes);
  if (launch && r == 0) run(graph);
  const int c = code(change(other));
  std::printf(" change %d %s", c, kept(other) ? "old" : "new");
  if (launch && c == 0) run(other);
  NEED(cuGraphDestroy(graph));
  NEED(cuGraphDestroy(other));
}

static CUgraphNode only(CUgraph graph) {
  CUgraphNode node;
  size_t n = 1;
  NEED(cuGraphGetNodes(graph, &node, &n));
  return node;
}

static void set(const char* name, long at, unsigned value, size_t w, size_t h, size_t pitch, unsigned element) {
  CUDA_MEMSET_NODE_PARAMS p{};
  p.dst = at < 0 ? 0 : dst + static_cast<CUdeviceptr>(at);
  p.value = value; p.width = w; p.height = h; p.pitch = pitch; p.elementSize = element;
  cudaMemsetParams q{};
  q.dst = reinterpret_cast<void*>(p.dst);
  q.value = value; q.width = w; q.height = h; q.pitch = pitch; q.elementSize = element;
  CUgraphNodeParams any{};
  any.type = CU_GRAPH_NODE_TYPE_MEMSET;
  any.memset.dst = p.dst; any.memset.value = value; any.memset.width = w; any.memset.height = h; any.memset.pitch = pitch;
  any.memset.elementSize = element; any.memset.ctx = ctx;
  CUDA_MEMSET_NODE_PARAMS old{};
  old.dst = dst + 1024; old.value = 9; old.width = 24; old.height = 2; old.pitch = 64; old.elementSize = 1;
  auto start = [&](CUgraph g) { CUgraphNode n; NEED(cuGraphAddMemsetNode(&n, g, nullptr, 0, &old, ctx)); return n; };
  auto kept = [&](CUgraph g) { CUDA_MEMSET_NODE_PARAMS k; NEED(cuGraphMemsetNodeGetParams(only(g), &k)); return k.dst == old.dst && k.width == old.width; };
  std::printf("set %s", name);
  both("driver", true, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemsetNode(n, g, nullptr, 0, &p, ctx); },
       [&](CUgraph g) { return cuGraphMemsetNodeSetParams(start(g), &p); }, kept);
  both("any", false, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddNode_v2(n, g, nullptr, nullptr, 0, &any); },
       [&](CUgraph g) { return cuGraphNodeSetParams(start(g), &any); }, kept);
  both("runtime", true, [&](CUgraphNode* n, CUgraph g) { return cudaGraphAddMemsetNode(n, g, nullptr, 0, &q); },
       [&](CUgraph g) { return cudaGraphMemsetNodeSetParams(start(g), &q); }, kept);
  std::printf("\n");
}

static CUgraphNode start_copy(CUgraph g) {
  CUgraphNode n;
  NEED(cudaGraphAddMemcpyNode1D(&n, g, nullptr, 0, reinterpret_cast<void*>(dst + 1024), reinterpret_cast<void*>(src), 24, cudaMemcpyDefault));
  return n;
}

static bool copy_kept(CUgraph g) {
  CUDA_MEMCPY3D k;
  NEED(cuGraphMemcpyNodeGetParams(only(g), &k));
  return k.dstDevice == dst + 1024 && k.WidthInBytes == 24;
}

static void copies(const char* name, const Side& from, const Side& to, size_t w, size_t h, size_t d) {
  const CUDA_MEMCPY3D p = copy(from, to, w, h, d);
  CUgraphNodeParams any{};
  any.type = CU_GRAPH_NODE_TYPE_MEMCPY;
  any.memcpy.copyCtx = ctx;
  any.memcpy.copyParams = p;
  std::printf("copy %s", name);
  both("driver", true, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemcpyNode(n, g, nullptr, 0, &p, ctx); },
       [&](CUgraph g) { return cuGraphMemcpyNodeSetParams(start_copy(g), &p); }, copy_kept);
  both("any", false, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddNode_v2(n, g, nullptr, nullptr, 0, &any); },
       [&](CUgraph g) { return cuGraphNodeSetParams(start_copy(g), &any); }, copy_kept);
  std::printf("\n");
}

// What the Driver and the Runtime say about a node of the Runtime
static void views(const char* name, CUgraphNode node) {
  CUDA_MEMCPY3D c;
  cudaMemcpy3DParms r;
  NEED(cuGraphMemcpyNodeGetParams(node, &c));
  NEED(cudaGraphMemcpyNodeGetParams(node, &r));
  std::printf("view %s driver %d %d %zu %zu %zu %zu size %zu %zu %zu runtime %d %zu %zu %zu %zu\n", name, c.srcMemoryType, c.dstMemoryType, c.srcPitch,
              c.srcHeight, c.dstPitch, c.dstHeight, c.WidthInBytes, c.Height, c.Depth, r.kind, r.srcPtr.pitch, r.srcPtr.ysize, r.dstPtr.pitch, r.dstPtr.ysize);
}

static void line(const char* name, long from, long to, size_t bytes, int kind) {
  const void* a = from < 0 ? nullptr : reinterpret_cast<void*>(src + static_cast<CUdeviceptr>(from));
  void* b = to < 0 ? nullptr : reinterpret_cast<void*>(dst + static_cast<CUdeviceptr>(to));
  const auto k = static_cast<cudaMemcpyKind>(kind);
  std::printf("line %s", name);
  CUgraph g;
  CUgraphNode n;
  NEED(cuGraphCreate(&g, 0));
  const bool ok = cudaGraphAddMemcpyNode1D(&n, g, nullptr, 0, b, a, bytes, k) == cudaSuccess;
  both("runtime", true, [&](CUgraphNode* m, CUgraph h) { return cudaGraphAddMemcpyNode1D(m, h, nullptr, 0, b, a, bytes, k); },
       [&](CUgraph h) { return cudaGraphMemcpyNodeSetParams1D(start_copy(h), b, a, bytes, k); }, copy_kept);
  std::printf("\n");
  if (ok) views(name, n);
  NEED(cuGraphDestroy(g));
}

static void area(const char* name, const Side& from, const Side& to, size_t w, size_t h, size_t d, int kind) {
  cudaMemcpy3DParms p{};
  p.srcPtr = cudaPitchedPtr{from.at < 0 ? nullptr : reinterpret_cast<void*>(src + static_cast<CUdeviceptr>(from.at)), from.pitch, from.pitch, from.height};
  p.dstPtr = cudaPitchedPtr{to.at < 0 ? nullptr : reinterpret_cast<void*>(dst + static_cast<CUdeviceptr>(to.at)), to.pitch, to.pitch, to.height};
  p.srcPos = cudaPos{from.x, from.y, from.z};
  p.dstPos = cudaPos{to.x, to.y, to.z};
  p.extent = cudaExtent{w, h, d};
  p.kind = static_cast<cudaMemcpyKind>(kind);
  std::printf("area %s", name);
  CUgraph g;
  CUgraphNode n;
  NEED(cuGraphCreate(&g, 0));
  const bool ok = cudaGraphAddMemcpyNode(&n, g, nullptr, 0, &p) == cudaSuccess;
  both("runtime", true, [&](CUgraphNode* m, CUgraph o) { return cudaGraphAddMemcpyNode(m, o, nullptr, 0, &p); },
       [&](CUgraph o) { return cudaGraphMemcpyNodeSetParams(start_copy(o), &p); }, copy_kept);
  std::printf("\n");
  if (ok) views(name, n);
  NEED(cuGraphDestroy(g));
}

int main() {
  CUdevice device;
  NEED(cuInit(0));
  NEED(cuDeviceGet(&device, 0));
  NEED(cuDevicePrimaryCtxRetain(&ctx, device));
  NEED(cuCtxSetCurrent(ctx));
  NEED(cuStreamCreate(&stream, 0));
  NEED(cuMemAlloc(&dst, kBytes));
  NEED(cuMemAlloc(&src, kBytes));
#define SET(name, ...) set(#name, __VA_ARGS__);
#define COPY(name, ...) copies(#name, __VA_ARGS__);
#define LINE(name, ...) line(#name, __VA_ARGS__);
#define AREA(name, ...) area(#name, __VA_ARGS__);
#include "cases.inc"
  std::fflush(stdout);
  std::_Exit(0);
}
