// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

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

struct Set { long at; unsigned value; size_t width, rows, pitch; unsigned element; };

static CUDA_MEMSET_NODE_PARAMS memset_of(const Set& s) {
  CUDA_MEMSET_NODE_PARAMS p{};
  p.dst = s.at < 0 ? 0 : dst + static_cast<CUdeviceptr>(s.at);
  p.value = s.value; p.width = s.width; p.height = s.rows; p.pitch = s.pitch; p.elementSize = s.element;
  return p;
}

static cudaMemsetParams runtime(const CUDA_MEMSET_NODE_PARAMS& p) {
  cudaMemsetParams q{};
  q.dst = reinterpret_cast<void*>(p.dst);
  q.value = p.value; q.width = p.width; q.height = p.height; q.pitch = p.pitch; q.elementSize = p.elementSize;
  return q;
}

static void run(CUgraphExec exec) {
  fill();
  const int launch = static_cast<int>(cuGraphLaunch(exec, stream));
  NEED(cuStreamSynchronize(stream));
  std::printf(" launch %d %08x", launch, digest());
}

// An executable graph of one node, changed by a call and then run
template <class Add, class Change>
static void changed(const char* how, Add add, Change change) {
  CUgraph graph;
  CUgraphNode node;
  CUgraphExec exec;
  NEED(cuGraphCreate(&graph, 0));
  NEED(add(&node, graph));
  NEED(cuGraphInstantiate(&exec, graph, 0));
  const int r = static_cast<int>(change(exec, node));
  std::printf(" %s %d", how, r);
  run(exec);
  NEED(cuGraphExecDestroy(exec));
  NEED(cuGraphDestroy(graph));
}

// The same change from a second graph
template <class Add, class Other>
static void updated(Add add, Other other) {
  CUgraph next;
  CUgraphNode node;
  NEED(cuGraphCreate(&next, 0));
  NEED(other(&node, next));
  CUgraphExecUpdateResultInfo info{};
  changed("update", add, [&](CUgraphExec e, CUgraphNode) { return cuGraphExecUpdate(e, next, &info); });
  std::printf(" result %d node %s", static_cast<int>(info.result), info.errorNode == node ? "new" : info.errorNode ? "other" : "none");
  NEED(cuGraphDestroy(next));
}

static void set(const char* name, const Set& from, const Set& to, int valid) {
  const CUDA_MEMSET_NODE_PARAMS a = memset_of(from), b = memset_of(to);
  const cudaMemsetParams q = runtime(b);
  CUgraphNodeParams any{};
  any.type = CU_GRAPH_NODE_TYPE_MEMSET;
  any.memset.dst = b.dst; any.memset.value = b.value; any.memset.width = b.width; any.memset.height = b.height; any.memset.pitch = b.pitch;
  any.memset.elementSize = b.elementSize; any.memset.ctx = ctx;
  auto add = [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemsetNode(n, g, nullptr, 0, &a, ctx); };
  std::printf("set %s", name);
  changed("driver", add, [&](CUgraphExec e, CUgraphNode n) { return cuGraphExecMemsetNodeSetParams(e, n, &b, ctx); });
  changed("any", add, [&](CUgraphExec e, CUgraphNode n) { return cuGraphExecNodeSetParams(e, n, &any); });
  changed("runtime", add, [&](CUgraphExec e, CUgraphNode n) { return cudaGraphExecMemsetNodeSetParams(e, n, &q); });
  if (valid) updated(add, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemsetNode(n, g, nullptr, 0, &b, ctx); });
  std::printf("\n");
}

static void copies(const char* name, const Side& f0, const Side& t0, size_t w0, size_t h0, size_t d0, const Side& f1, const Side& t1, size_t w1, size_t h1,
                   size_t d1, int valid) {
  const CUDA_MEMCPY3D a = copy(f0, t0, w0, h0, d0), b = copy(f1, t1, w1, h1, d1);
  CUgraphNodeParams any{};
  any.type = CU_GRAPH_NODE_TYPE_MEMCPY;
  any.memcpy.copyCtx = ctx;
  any.memcpy.copyParams = b;
  auto add = [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemcpyNode(n, g, nullptr, 0, &a, ctx); };
  std::printf("copy %s", name);
  changed("driver", add, [&](CUgraphExec e, CUgraphNode n) { return cuGraphExecMemcpyNodeSetParams(e, n, &b, ctx); });
  changed("any", add, [&](CUgraphExec e, CUgraphNode n) { return cuGraphExecNodeSetParams(e, n, &any); });
  if (valid) updated(add, [&](CUgraphNode* n, CUgraph g) { return cuGraphAddMemcpyNode(n, g, nullptr, 0, &b, ctx); });
  std::printf("\n");
}

// Runtime copies: each kind changed to each kind, and other wrong changes of a copy between devices
static void kinds() {
  void* to = reinterpret_cast<void*>(dst);
  const void* from = reinterpret_cast<void*>(src);
  for (int a = 0; a < 5; ++a) {
    std::printf("kind %d to", a);
    for (int b : {0, 1, 2, 3, 4, 9}) {
      auto add = [&](CUgraphNode* n, CUgraph g) { return cudaGraphAddMemcpyNode1D(n, g, nullptr, 0, to, from, 16, static_cast<cudaMemcpyKind>(a)); };
      char how[8];
      std::snprintf(how, sizeof how, "%d:", b);
      changed(how, add, [&](CUgraphExec e, CUgraphNode n) { return cudaGraphExecMemcpyNodeSetParams1D(e, n, to, from, 24, static_cast<cudaMemcpyKind>(b)); });
    }
    std::printf("\n");
  }
  auto add = [&](CUgraphNode* n, CUgraph g) { return cudaGraphAddMemcpyNode1D(n, g, nullptr, 0, to, from, 16, cudaMemcpyDeviceToDevice); };
  auto one = [&](const char* how, void* b, const void* a, size_t bytes, int kind) {
    changed(how, add, [&](CUgraphExec e, CUgraphNode n) { return cudaGraphExecMemcpyNodeSetParams1D(e, n, b, a, bytes, static_cast<cudaMemcpyKind>(kind)); });
  };
  std::printf("line");
  one("from_null", to, nullptr, 16, 3);
  one("to_null", nullptr, from, 16, 3);
  one("empty", to, from, 0, 3);
  one("empty_kind_9", to, from, 0, 9);
  one("null_kind_9", to, nullptr, 16, 9);
  std::printf("\narea");
  auto many = [&](const char* how, size_t w, size_t h, size_t d, size_t pitch, int kind) {
    cudaMemcpy3DParms p{};
    p.srcPtr = cudaPitchedPtr{const_cast<void*>(from), pitch, pitch, h};
    p.dstPtr = cudaPitchedPtr{to, pitch, pitch, h};
    p.extent = cudaExtent{w, h, d};
    p.kind = static_cast<cudaMemcpyKind>(kind);
    changed(how, add, [&](CUgraphExec e, CUgraphNode n) { return cudaGraphExecMemcpyNodeSetParams(e, n, &p); });
  };
  many("row", 24, 1, 1, 32, 3);
  many("rows", 8, 2, 1, 32, 3);
  many("rows_pitch_short", 16, 2, 1, 8, 3);
  many("row_pitch_short", 16, 1, 1, 8, 3);
  many("no_rows", 16, 0, 1, 32, 3);
  many("kind_9", 16, 1, 1, 32, 9);
  std::printf("\n");
}

static int calls;
static void count(void*) { ++calls; }

// A set, a copy of it and a host function. Shows which nodes still lead to the executable graph.
struct Chain {
  CUgraph graph;
  CUgraphNode nodes[3];
  CUgraphExec exec;
  CUDA_MEMSET_NODE_PARAMS set{};
  CUDA_MEMCPY3D move{};
  CUDA_HOST_NODE_PARAMS host{};
  Chain() {
    set.dst = dst; set.value = 1; set.width = 16; set.height = 1; set.elementSize = 1;
    move.srcMemoryType = move.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    move.srcDevice = dst; move.dstDevice = dst + 64; move.WidthInBytes = 16; move.Height = 1; move.Depth = 1;
    host.fn = count;
    NEED(cuGraphCreate(&graph, 0));
    NEED(cuGraphAddMemsetNode(&nodes[0], graph, nullptr, 0, &set, ctx));
    NEED(cuGraphAddMemcpyNode(&nodes[1], graph, &nodes[0], 1, &move, ctx));
    NEED(cuGraphAddHostNode(&nodes[2], graph, &nodes[1], 1, &host));
    NEED(cuGraphInstantiate(&exec, graph, 0));
  }
  void show(const char* when, unsigned value) {
    set.value = value;
    unsigned enabled = 9;
    const cudaMemsetParams q = runtime(set);
    const int r[] = {static_cast<int>(cuGraphExecMemsetNodeSetParams(exec, nodes[0], &set, ctx)), static_cast<int>(cudaGraphExecMemsetNodeSetParams(exec, nodes[0], &q)),
                     static_cast<int>(cuGraphExecMemcpyNodeSetParams(exec, nodes[1], &move, ctx)), static_cast<int>(cuGraphExecHostNodeSetParams(exec, nodes[2], &host)),
                     static_cast<int>(cuGraphNodeSetEnabled(exec, nodes[0], 1)), static_cast<int>(cuGraphNodeGetEnabled(exec, nodes[0], &enabled))};
    std::printf("%s set %d %d copy %d host %d enable %d enabled %d %u", when, r[0], r[1], r[2], r[3], r[4], r[5], enabled);
    run(exec);
    std::printf(" calls %d\n", calls);
  }
};

static void lives() {
  Chain a;
  a.show("whole", 2);
  NEED(cuGraphDestroyNode(a.nodes[0]));
  a.show("set_destroyed", 3);
  NEED(cuGraphDestroyNode(a.nodes[2]));
  a.show("host_destroyed", 4);
  CUgraphExecUpdateResultInfo info{};
  int r = static_cast<int>(cuGraphExecUpdate(a.exec, a.graph, &info));
  std::printf("update_after %d %d", r, static_cast<int>(info.result));
  run(a.exec);
  std::printf("\n");

  Chain b;
  NEED(cuGraphDestroy(b.graph));
  b.show("graph_destroyed", 5);

  Chain c;
  CUgraph clone;
  CUgraphNode twin;
  NEED(cuGraphClone(&clone, c.graph));
  NEED(cuGraphNodeFindInClone(&twin, c.nodes[0], clone));
  r = static_cast<int>(cuGraphExecMemsetNodeSetParams(c.exec, twin, &c.set, ctx));
  const int u = static_cast<int>(cuGraphExecUpdate(c.exec, clone, &info));
  std::printf("clone before %d update %d after %d\n", r, u, static_cast<int>(cuGraphExecMemsetNodeSetParams(c.exec, twin, &c.set, ctx)));
  c.show("original", 6);
  NEED(cuGraphDestroy(clone));
  c.show("clone_destroyed", 7);
}

// Three sets in a row or in a graph inside. The second change does not fit, so none of them may change.
static void whole_updates() {
  for (int inside = 0; inside < 2; ++inside) {
    for (int bad = 0; bad < 2; ++bad) {
      CUgraph graphs[2];
      CUgraphNode nodes[2][3], holder[2] = {};
      for (int k = 0; k < 2; ++k) {
        CUgraph in;
        NEED(cuGraphCreate(&graphs[k], 0));
        NEED(cuGraphCreate(&in, 0));
        const CUgraph target[3] = {graphs[k], inside ? in : graphs[k], inside ? in : graphs[k]};
        for (int i = 0; i < 3; ++i) {
          const Set s = {i * 64, static_cast<unsigned>(k + 1), 8, k && bad && i == 1 ? 2u : 1u, 16, 1};
          const CUDA_MEMSET_NODE_PARAMS p = memset_of(s);
          const bool first = i == 0 || (inside && i == 1);
          NEED(cuGraphAddMemsetNode(&nodes[k][i], target[i], first ? nullptr : &nodes[k][i - 1], first ? 0 : 1, &p, ctx));
        }
        if (inside) NEED(cuGraphAddChildGraphNode(&holder[k], graphs[k], &nodes[k][0], 1, in));
        NEED(cuGraphDestroy(in));
      }
      CUgraphExec exec;
      NEED(cuGraphInstantiate(&exec, graphs[0], 0));
      CUgraphExecUpdateResultInfo info{};
      const int r = static_cast<int>(cuGraphExecUpdate(exec, graphs[1], &info));
      CUgraphNode want = nodes[1][1];
      if (inside) {
        CUgraph copy_of;
        CUgraphNode in_copy[2];
        size_t n = 2;
        NEED(cuGraphChildGraphNodeGetGraph(holder[1], &copy_of));
        NEED(cuGraphGetRootNodes(copy_of, in_copy, &n));
        want = in_copy[0];
      }
      std::printf("together inside %d bad %d: %d %d node %s", inside, bad, r, static_cast<int>(info.result),
                  info.errorNode == want ? "second" : info.errorNode ? "other" : "none");
      run(exec);
      if (inside) {
        CUgraph child;
        NEED(cuGraphChildGraphNodeGetGraph(holder[1], &child));
        std::printf(" direct %d", static_cast<int>(cuGraphExecChildGraphNodeSetParams(exec, holder[0], child)));
        run(exec);
      }
      std::printf("\n");
      NEED(cuGraphExecDestroy(exec));
      NEED(cuGraphDestroy(graphs[0]));
      NEED(cuGraphDestroy(graphs[1]));
    }
  }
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
#include "cases.inc"
  kinds();
  lives();
  whole_updates();
  std::fflush(stdout);
  std::_Exit(0);
}
