// SPDX-License-Identifier: Apache-2.0
// Runs the programs of cases.inc with the Driver and the Runtime in each mode
// of capture. After each step it prints the result and which of the streams
// a, b and c record (1) or have a recording with an error (2). The work is a
// set of 16 bytes.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <sstream>
#include <string>
#include <thread>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;
static CUdeviceptr memory;
static bool rt;

static int end(CUstream s) {
  CUgraph g = reinterpret_cast<CUgraph>(8);
  const int r = rt ? static_cast<int>(cudaStreamEndCapture(s, &g)) : static_cast<int>(cuStreamEndCapture(s, &g));
  if (r) {
    printf(" %s", !g ? "null" : g == reinterpret_cast<CUgraph>(8) ? "kept" : "set");
  } else {
    size_t nodes = 0, edges = 0;
    OK(cuGraphGetNodes(g, nullptr, &nodes));
    OK(cuGraphGetEdges(g, nullptr, nullptr, nullptr, &edges));
    printf(" %zun%zue", nodes, edges);
    OK(cuGraphDestroy(g));
  }
  return r;
}

static int query(CUevent e) {
  int r;
  do r = rt ? static_cast<int>(cudaEventQuery(e)) : static_cast<int>(cuEventQuery(e)); while (r == CUDA_ERROR_NOT_READY);
  return r;
}

static void run(const char* text, int mode) {
  std::map<std::string, CUstream> stream;
  std::map<std::string, CUevent> event;
  for (const char* s : {"a", "b", "c"}) OK(cuStreamCreate(&stream[s], 0));
  for (const char* e : {"x", "y", "z"}) OK(cuEventCreate(&event[e], 0));
  std::istringstream steps(text);
  for (std::string step; std::getline(steps, step, ';');) {
    std::istringstream in(step);
    std::string op, p, q;
    in >> op >> p >> q;
    int r = -1;
    if (op == "begin") r = rt ? static_cast<int>(cudaStreamBeginCapture(stream.at(p), static_cast<cudaStreamCaptureMode>(mode))) : static_cast<int>(cuStreamBeginCapture(stream.at(p), static_cast<CUstreamCaptureMode>(mode)));
    if (op == "work") r = rt ? static_cast<int>(cudaMemsetAsync(reinterpret_cast<void*>(memory), 1, 16, stream.at(p))) : static_cast<int>(cuMemsetD8Async(memory, 1, 16, stream.at(p)));
    if (op == "rec") r = rt ? static_cast<int>(cudaEventRecord(event.at(p), stream.at(q))) : static_cast<int>(cuEventRecord(event.at(p), stream.at(q)));
    if (op == "wait") r = rt ? static_cast<int>(cudaStreamWaitEvent(stream.at(p), event.at(q), 0)) : static_cast<int>(cuStreamWaitEvent(stream.at(p), event.at(q), 0));
    if (op == "sync") r = rt ? static_cast<int>(cudaEventSynchronize(event.at(p))) : static_cast<int>(cuEventSynchronize(event.at(p)));
    if (op == "query") r = query(event.at(p));
    if (op == "ask") std::thread([&] { OK(cuCtxSetCurrent(ctx)); r = query(event.at(p)); }).join();
    if (op == "end") r = end(stream.at(p));
    if (op == "other") std::thread([&] { OK(cuCtxSetCurrent(ctx)); r = end(stream.at(p)); }).join();
    printf(" %s=%d/", op.c_str(), r);
    for (const char* s : {"a", "b", "c"}) {
      CUstreamCaptureStatus st;
      OK(cuStreamIsCapturing(stream.at(s), &st));
      printf("%d", st);
    }
  }
  printf("\n");
  for (auto& s : stream) {
    CUstreamCaptureStatus st;
    OK(cuStreamIsCapturing(s.second, &st));
    if (st) {
      CUgraph g = nullptr;
      if (!cuStreamEndCapture(s.second, &g)) OK(cuGraphDestroy(g));
    }
  }
  for (auto& e : event) OK(cuEventDestroy(e.second));
  for (auto& s : stream) OK(cuStreamDestroy(s.second));
}

int main() {
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuMemAlloc(&memory, 64));
  for (int mode = 0; mode < 3; ++mode) {
    for (int k = 0; k < 2; ++k) {
      rt = k == 1;
      int i = 0;
#define CASE(text) printf("%d %s %d", mode, rt ? "runtime" : "driver", i++); run(text, mode); fflush(stdout);
#include "cases.inc"
    }
  }
  return 0;
}
