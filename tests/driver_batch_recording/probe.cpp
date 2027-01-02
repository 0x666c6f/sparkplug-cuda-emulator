// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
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

constexpr size_t N = 16;
static CUstream stream;
static CUdeviceptr a, b, source, managed;  // a and b are the targets

static char content(CUdeviceptr q) {
  unsigned char got[N];
  check(cuMemcpyDtoH(got, q, N));
  for (const unsigned char byte : got) {
    if (byte != got[0]) return '?';
  }
  return static_cast<char>('0' + got[0]);
}

// Record one call and a set of four bytes after it, then run the graph. The source has 7 while the stream records and 9 when the graph runs.
template <class Call>
static void record(const char* name, Call call) {
  check(cuMemsetD8(a, 0, 64));
  check(cuMemsetD8(b, 0, 4096));
  check(cuMemsetD8(source, 7, 64));
  check(cuStreamCreate(&stream, 0));
  check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_RELAXED));
  const int rc = static_cast<int>(call());
  CUstreamCaptureStatus status;
  check(cuStreamGetCaptureInfo(stream, &status, nullptr, nullptr, nullptr, nullptr, nullptr));
  const int next = cuMemsetD8Async(b + 1024, 1, 4, stream);
  CUgraph graph = nullptr;
  const int end = cuStreamEndCapture(stream, &graph);
  std::printf("%s rc %d status %d next %d end %d early %c%c", name, rc, status, next, end, content(a), content(b));
  if (end == 0) {
    size_t count = 8;
    CUgraphNode nodes[8];
    check(cuGraphGetNodes(graph, nodes, &count));
    int types[16] = {};
    for (size_t i = 0; i < count; ++i) {
      CUgraphNodeType type;
      check(cuGraphNodeGetType(nodes[i], &type));
      ++types[type];
    }
    --types[CU_GRAPH_NODE_TYPE_MEMSET];  // the set after the call
    std::printf(" nodes");
    for (int type = 0; type < 16; ++type) {
      for (int i = 0; i < types[type]; ++i) std::printf(" %d", type);
    }
    check(cuMemsetD8(source, 9, 64));
    CUgraphExec run;
    check(cuGraphInstantiate(&run, graph, 0));
    const int launch = cuGraphLaunch(run, stream);
    check(cuStreamSynchronize(stream));
    std::printf(" launch %d late %c%c", launch, content(a), content(b));
    check(cuGraphExecDestroy(run));
    check(cuGraphDestroy(graph));
  }
  std::putchar('\n');
  std::fflush(stdout);
  check(cuStreamDestroy(stream));
}

static void setup() {
  check(cuMemAlloc(&a, 4096));
  check(cuMemAlloc(&b, 4096));
  check(cuMemAlloc(&source, 4096));
  check(cuMemAllocManaged(&managed, 4 << 20, CU_MEM_ATTACH_GLOBAL));
}

static void finish(CUdevice dev) {
  for (const CUdeviceptr q : {a, b, source, managed}) check(cuMemFree(q));
  check(cuDevicePrimaryCtxRelease(dev));
}

static void flat(const std::string& name, CUdeviceptr second, CUdeviceptr second_source, size_t second_size, int order = 1, size_t count = 2,
                 size_t attributes = 1) {
  CUdeviceptr dst[2] = {a, second}, src[2] = {source, second_source};
  void* to[2] = {reinterpret_cast<void*>(dst[0]), reinterpret_cast<void*>(dst[1])};
  const void* from[2] = {reinterpret_cast<void*>(src[0]), reinterpret_cast<void*>(src[1])};
  size_t size[2] = {N, second_size}, index = 0;
  CUmemcpyAttributes cu{};
  cu.srcAccessOrder = static_cast<CUmemcpySrcAccessOrder>(order);
  cudaMemcpyAttributes rt{};
  rt.srcAccessOrder = static_cast<cudaMemcpySrcAccessOrder>(order);
  record((name + " driver").c_str(), [&] { return cuMemcpyBatchAsync(dst, src, size, count, &cu, &index, attributes, stream); });
  record((name + " runtime").c_str(), [&] { return cudaMemcpyBatchAsync(to, from, size, count, &rt, &index, attributes, stream); });
}

template <class Op, class Type, class Order>
static Op op(CUdeviceptr dst, size_t width, int order) {
  Op o{};
  o.src.type = o.dst.type = static_cast<Type>(1);
  std::memcpy(&o.src.op.ptr.ptr, &source, sizeof(source));
  std::memcpy(&o.dst.op.ptr.ptr, &dst, sizeof(dst));
  o.extent.width = width, o.extent.height = o.extent.depth = 2;
  o.srcAccessOrder = static_cast<Order>(order);
  return o;
}

static void rows(const std::string& name, CUdeviceptr second, size_t width = 4, int order = 1, size_t count = 2) {
  CUDA_MEMCPY3D_BATCH_OP cu[2] = {op<CUDA_MEMCPY3D_BATCH_OP, CUmemcpy3DOperandType, CUmemcpySrcAccessOrder>(a, 4, 1),
                                  op<CUDA_MEMCPY3D_BATCH_OP, CUmemcpy3DOperandType, CUmemcpySrcAccessOrder>(second, width, order)};
  cudaMemcpy3DBatchOp rt[2] = {op<cudaMemcpy3DBatchOp, cudaMemcpy3DOperandType, cudaMemcpySrcAccessOrder>(a, 4, 1),
                               op<cudaMemcpy3DBatchOp, cudaMemcpy3DOperandType, cudaMemcpySrcAccessOrder>(second, width, order)};
  record((name + " driver").c_str(), [&] { return cuMemcpy3DBatchAsync(count, cu, 0, stream); });
  record((name + " runtime").c_str(), [&] { return cudaMemcpy3DBatchAsync(count, rt, 0, stream); });
}

int main() {
  const CUdevice dev = start();
  setup();
  flat("flat", b, source, N);
  flat("flat_size0", b, source, 0);
  flat("flat_null_target", 0, source, N);
  flat("flat_null_source", b, 0, N);
  flat("flat_past_end", managed + (4 << 20) - N / 2, source, N);
  rows("rows", b);
  rows("rows_null_target", 0);
  flat("flat_order0", b, source, N, 0);
  flat("flat_no_attributes", b, source, N, 1, 2, 0);
  flat("flat_empty", b, source, N, 1, 0, 0);
  rows("rows_width0", b, 0);
  rows("rows_order0", b, 4, 0);
  rows("rows_empty", b, 4, 1, 0);
  finish(dev);
}
