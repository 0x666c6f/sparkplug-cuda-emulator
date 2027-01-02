// SPDX-License-Identifier: Apache-2.0
// Which context is current, how long the primary context stays active, and
// events beside streams of other contexts. Two contexts of cuCtxCreate, A and
// B, live from start to end. The handle of the primary context, P, is only
// passed on while the context is not active. No memory is read or written.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext P, A, B;

static std::string name(CUcontext c) { return !c ? "none" : c == P ? "P" : c == A ? "A" : c == B ? "B" : "?"; }
static void put(const char* s) {
  CUcontext x;
  while (cuCtxPopCurrent(&x) == CUDA_SUCCESS) {}
  for (; *s; ++s) OK(cuCtxPushCurrent(*s == 'A' ? A : *s == 'B' ? B : P));
}
static int active() {
  unsigned flags;
  int a = 9;
  OK(cuDevicePrimaryCtxGetState(0, &flags, &a));
  return a;
}
// No context current, and no reference to the primary context.
static void clear() {
  put("");
  int n = 0;
  while (cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS && ++n < 1000) {}
  OK(cuDevicePrimaryCtxReset(0));
}
// The stack from its bottom, and whether the primary context is active.
static void show() {
  std::vector<CUcontext> all;
  CUcontext x;
  while (cuCtxPopCurrent(&x) == CUDA_SUCCESS) all.push_back(x);
  printf(" <");
  while (!all.empty()) {
    printf("%s", name(all.back()).c_str());
    OK(cuCtxPushCurrent(all.back()));
    all.pop_back();
  }
  printf("> %d", active());
}
static std::string context_of(void* p) {
  CUcontext c = nullptr;
  const int r = cuPointerGetAttribute(&c, CU_POINTER_ATTRIBUTE_CONTEXT, reinterpret_cast<CUdeviceptr>(p));
  return r ? "error" : name(c);
}

static unsigned state = 1;
static unsigned below(unsigned n) { return (state = state * 1103515245u + 12345u) / 65536 % n; }

int main() {
  CUcontext x = reinterpret_cast<CUcontext>(8);
  int number = 9;
  void* p = nullptr;
  size_t v = 0;
  {  // each call in its own statement, in this order: argument order is unspecified
    const int pop = cuCtxPopCurrent(&x), push = cuCtxPushCurrent(nullptr), set = cuCtxSetCurrent(nullptr);
    const int get = cuCtxGetCurrent(&x), release = cuDevicePrimaryCtxRelease(0);
    printf("before cuInit %d %d %d %d %d\n", pop, push, set, get, release);
  }
  OK(cuInit(0));
  printf("pop from nothing %d", cuCtxPopCurrent(&x));
  {
    const char* output = x == reinterpret_cast<CUcontext>(8) ? "kept" : "written";
    const int pop = cuCtxPopCurrent(nullptr), push = cuCtxPushCurrent(nullptr), release = cuDevicePrimaryCtxRelease(0);
    const int reset = cuDevicePrimaryCtxReset(0), now = active();
    printf(" output %s %d, push none %d, release %d reset %d active %d\n", output, pop, push, release, reset, now);
  }

  OK(cuDevicePrimaryCtxSetFlags(0, CU_CTX_SCHED_YIELD));
  OK(cuDevicePrimaryCtxRetain(&P, 0));
  OK(cuDevicePrimaryCtxRelease(0));
  unsigned flags;
  OK(cuDevicePrimaryCtxGetState(0, &flags, &number));
  printf("flags after the last release %u %d\n", flags, number);
  OK(cuDevicePrimaryCtxSetFlags(0, 0));
  number = 9;
  printf("cudaGetDevice %d", cudaGetDevice(&number));
  printf(" %d", number);
  show();
  printf(" cudaSetDevice %d", cudaSetDevice(0));
  show();
  OK(cuDevicePrimaryCtxRelease(0));
  printf(" released");
  show();
  printf("\n");
  OK(cuCtxCreate(&A, nullptr, 0, 0));
  OK(cuCtxCreate(&B, nullptr, 0, 0));

  // One call on each stack, with an active and an inactive primary context.
  const struct { const char* name; std::function<int()> call; } calls[] = {
      {"cudaGetDevice", [&] { return cudaGetDevice(&number); }},
      {"cudaSetDevice", [&] { return cudaSetDevice(0); }},
      {"cudaSetDevice_bad", [&] { return cudaSetDevice(5); }},
      {"cudaSetValidDevices", [&] { int d = 0; return static_cast<int>(cudaSetValidDevices(&d, 1)); }},
      {"cudaDeviceSynchronize", [&] { return cudaDeviceSynchronize(); }},
      {"cudaDeviceGetLimit", [&] { return cudaDeviceGetLimit(&v, cudaLimitStackSize); }},
      {"cudaMalloc", [&] {
         const int r = cudaMalloc(&p, 64);
         if (!r) { printf(" of %s", context_of(p).c_str()); OK(cudaFree(p)); }
         return r;
       }},
      {"cudaMallocHost", [&] {
         const int r = cudaMallocHost(&p, 64);
         if (!r) { printf(" of %s", context_of(p).c_str()); OK(cudaFreeHost(p)); }
         return r;
       }},
      {"cudaStreamCreate", [&] {
         cudaStream_t s;
         const int r = cudaStreamCreate(&s);
         CUcontext c = nullptr;
         if (!r) { OK(cuStreamGetCtx(s, &c)); printf(" of %s", name(c).c_str()); OK(cudaStreamDestroy(s)); }
         return r;
       }},
      {"cudaEventCreate", [&] {
         cudaEvent_t e;
         const int r = cudaEventCreate(&e);
         if (!r) OK(cudaEventDestroy(e));
         return r;
       }},
      {"cudaDeviceReset", [&] { return cudaDeviceReset(); }},
      {"cuMemAlloc", [&] {
         CUdeviceptr d;
         const int r = cuMemAlloc(&d, 64);
         if (!r) OK(cuMemFree(d));
         return r;
       }},
      {"cuCtxSynchronize", [&] { return cuCtxSynchronize(); }},
      {"cuCtxGetLimit", [&] { return cuCtxGetLimit(&v, CU_LIMIT_STACK_SIZE); }},
      {"cuCtxGetDevice", [&] { return cuCtxGetDevice(&number); }},
      {"cuCtxGetFlags", [&] { return cuCtxGetFlags(&flags); }},
      {"cuCtxGetApiVersion", [&] { unsigned version; return cuCtxGetApiVersion(nullptr, &version); }},
      {"cuCtxGetId", [&] { unsigned long long id; return cuCtxGetId(nullptr, &id); }},
      {"cuStreamCreate", [&] {
         CUstream s;
         const int r = cuStreamCreate(&s, 0);
         if (!r) OK(cuStreamDestroy(s));
         return r;
       }},
      {"cuCtxSetCurrent_none", [&] { return cuCtxSetCurrent(nullptr); }},
      {"cuCtxPushCurrent_none", [&] { return cuCtxPushCurrent(nullptr); }},
      {"cuCtxDestroy_P", [&] { return cuCtxDestroy(P); }},
      {"cuDevicePrimaryCtxRelease", [&] { return cuDevicePrimaryCtxRelease(0); }},
      {"cuDevicePrimaryCtxReset", [&] { return cuDevicePrimaryCtxReset(0); }},
      {"cuDevicePrimaryCtxRetain", [&] { return cuDevicePrimaryCtxRetain(&x, 0); }},
  };
  for (bool on : {false, true}) {  // it takes long to activate the primary context, so few calls change that
    for (const auto& c : calls) {
      for (const char* stack : {"", "A", "P", "AB", "PA", "AP"}) {
        if (active() && !on) OK(cuDevicePrimaryCtxReset(0));
        if (!active() && on) OK(cuDevicePrimaryCtxRetain(&x, 0));
        put(stack);
        printf("%s %s <%s>", on ? "active" : "inactive", c.name, stack);
        printf(" %d", c.call());
        show();
        printf("\n");
      }
    }
  }

  // References: how many releases it takes after what a program did.
  const struct { const char* name; std::function<void()> call; } uses[] = {
      {"retain", [&] { OK(cuDevicePrimaryCtxRetain(&x, 0)); }},
      {"retain_twice", [&] { OK(cuDevicePrimaryCtxRetain(&x, 0)); OK(cuDevicePrimaryCtxRetain(&x, 0)); }},
      {"cudaSetDevice", [&] { OK(cudaSetDevice(0)); }},
      {"cudaSetDevice_twice", [&] { OK(cudaSetDevice(0)); OK(cudaSetDevice(0)); }},
      {"cudaMalloc", [&] { OK(cudaMalloc(&p, 64)); OK(cudaFree(p)); }},
      {"cudaSetDevice_retain", [&] { OK(cudaSetDevice(0)); OK(cuDevicePrimaryCtxRetain(&x, 0)); }},
      {"retain_cudaSetDevice", [&] { OK(cuDevicePrimaryCtxRetain(&x, 0)); OK(cudaSetDevice(0)); }},
      {"retain_cudaMalloc", [&] { OK(cuDevicePrimaryCtxRetain(&x, 0)); OK(cudaMalloc(&p, 64)); OK(cudaFree(p)); }},
      {"retain_current_cudaMalloc", [&] {
         OK(cuDevicePrimaryCtxRetain(&x, 0));
         OK(cuCtxSetCurrent(P));
         OK(cudaMalloc(&p, 64));
         OK(cudaFree(p));
       }},
      {"retain_reset", [&] { OK(cuDevicePrimaryCtxRetain(&x, 0)); OK(cuDevicePrimaryCtxReset(0)); }},
      {"cudaSetDevice_reset", [&] { OK(cudaSetDevice(0)); OK(cuDevicePrimaryCtxReset(0)); }},
      {"cudaSetDevice_reset_cudaSetDevice", [&] { OK(cudaSetDevice(0)); OK(cuDevicePrimaryCtxReset(0)); OK(cudaSetDevice(0)); }},
      {"cudaSetDevice_reset_cudaMalloc", [&] {
         OK(cudaSetDevice(0));
         OK(cuDevicePrimaryCtxReset(0));
         OK(cudaMalloc(&p, 64));
         OK(cudaFree(p));
       }},
      {"cudaSetDevice_cudaDeviceReset", [&] { OK(cudaSetDevice(0)); OK(cudaDeviceReset()); }},
      {"cudaSetDevice_cudaDeviceReset_cudaSetDevice", [&] { OK(cudaSetDevice(0)); OK(cudaDeviceReset()); OK(cudaSetDevice(0)); }},
      {"cudaSetDevice_release_cudaSetDevice", [&] { OK(cudaSetDevice(0)); OK(cuDevicePrimaryCtxRelease(0)); OK(cudaSetDevice(0)); }},
      {"cudaSetDevice_release_retain_cudaSetDevice", [&] {
         OK(cudaSetDevice(0));
         OK(cuDevicePrimaryCtxRelease(0));
         OK(cuDevicePrimaryCtxRetain(&x, 0));
         OK(cudaSetDevice(0));
       }},
      {"cudaSetDevice_cudaDeviceReset_retain_current_cudaMalloc", [&] {
         OK(cudaSetDevice(0));
         OK(cudaDeviceReset());
         OK(cuDevicePrimaryCtxRetain(&x, 0));
         OK(cuCtxSetCurrent(P));
         OK(cudaMalloc(&p, 64));
         OK(cudaFree(p));
       }},
      {"retain_twice_reset_cudaSetDevice", [&] {
         OK(cuDevicePrimaryCtxRetain(&x, 0));
         OK(cuDevicePrimaryCtxRetain(&x, 0));
         OK(cuDevicePrimaryCtxReset(0));
         OK(cudaSetDevice(0));
       }},
  };
  put("P");
  OK(cuDevicePrimaryCtxReset(0));
  flags = 99;
  number = cuCtxGetFlags(&flags);
  printf("flags of an inactive context %d %u", number, flags);
  OK(cuDevicePrimaryCtxSetFlags(0, CU_CTX_SCHED_YIELD));
  number = cuCtxGetFlags(&flags);
  printf(" %d %u\n", number, flags);
  OK(cuDevicePrimaryCtxSetFlags(0, 0));
  for (const auto& u : uses) {
    clear();
    u.call();
    printf("references %s", u.name);
    for (int i = 0; i < 4; ++i) {
      printf(" %d", cuDevicePrimaryCtxRelease(0));
      show();
    }
    printf("\n");
  }

  // The primary context keeps its handle, and has a new number each time.
  clear();
  unsigned long long before = 0, now = 0;
  printf("numbers");
  for (int i = 0; i < 4; ++i) {
    OK(cuDevicePrimaryCtxRetain(&x, 0));
    OK(cuCtxGetId(x, &now));
    printf(" %d %d", x == P, now > before);
    before = now;
    if (i % 2) OK(cuDevicePrimaryCtxRelease(0));
    else OK(cuDevicePrimaryCtxReset(0));
  }
  printf("\n");

  // Events beside streams. The primary context comes and goes in between.
  CUstream streams[5];
  CUevent events[3];
  void* memory[2];
  for (int i : {0, 1}) {
    put(i ? "B" : "A");
    OK(cuStreamCreate(&streams[i], 0));
    OK(cuEventCreate(&events[i], 0));
    OK(cudaMalloc(&memory[i], 64));
  }
  OK(cuDevicePrimaryCtxRetain(&x, 0));
  OK(cuDevicePrimaryCtxReset(0));
  {
    const int sync = cuStreamSynchronize(streams[0]), query = cuEventQuery(events[1]);
    const std::string first = context_of(memory[0]), second = context_of(memory[1]);
    printf("others after a reset %d %d %s %s\n", sync, query, first.c_str(), second.c_str());
  }
  OK(cuDevicePrimaryCtxRetain(&x, 0));
  put("P");
  OK(cuStreamCreate(&streams[2], 0));
  OK(cuEventCreate(&events[2], 0));
  streams[3] = nullptr;
  streams[4] = CU_STREAM_PER_THREAD;
  for (const char* current : {"A", "B", "P"}) {
    put(current);
    for (int i = 0; i < 5; ++i) {
      CUcontext c = nullptr;
      printf("events <%s> stream %d", current, i);
      const int r = cuStreamGetCtx(streams[i], &c);
      printf(" %d %s", r, name(c).c_str());
      for (CUevent e : events) {
        const int d = cuEventRecord(e, streams[i]), q = cudaEventRecord(e, streams[i]);
        printf(" %d %d %d", d, q, cuStreamWaitEvent(streams[i], e, 0));
      }
      printf("\n");
    }
    for (int i : {0, 1, 2}) OK(cuEventRecord(events[i], streams[i]));
    for (int i : {0, 1, 2}) OK(cuStreamSynchronize(streams[i]));
    printf("times <%s>", current);
    for (CUevent a : events) {
      for (CUevent b : events) {
        float ms;
        const int r = cuEventElapsedTime(&ms, a, b);
        printf(" %d %d", r, cudaEventElapsedTime(&ms, a, b));
      }
    }
    printf(" contexts");
    for (CUcontext c : {A, B, P}) {
      for (CUevent e : events) {
        const int r = cuCtxRecordEvent(c, e);
        printf(" %d %d", r, cuCtxWaitEvent(c, e));
      }
    }
    printf("\n");
    for (const char* c : {"A", "B", "P"}) { put(c); OK(cuCtxSynchronize()); }
  }
  for (int i : {0, 1, 2}) {  // while a stream records
    CUgraph graph = nullptr;
    OK(cuStreamBeginCapture(streams[0], CU_STREAM_CAPTURE_MODE_RELAXED));
    printf("recording, event %d: %d", i, cuEventRecord(events[i], streams[0]));
    CUstreamCaptureStatus status;
    OK(cuStreamIsCapturing(streams[0], &status));
    printf(" %d", static_cast<int>(status));
    printf(" %d\n", cuStreamEndCapture(streams[0], &graph));
    if (graph) OK(cuGraphDestroy(graph));
  }
  OK(cuEventDestroy(events[2]));
  OK(cuStreamDestroy(streams[2]));

  // A pseudo-random program.
  clear();
  for (int step = 0; step < 300; ++step) {
    const unsigned what = below(14);
    int r = 0;
    CUcontext out = nullptr;
    const CUcontext some = what % 3 == 0 ? A : what % 3 == 1 ? B : P;
    if (what < 3) r = cuCtxPushCurrent(some);
    else if (what < 6) r = cuCtxSetCurrent(some);
    else if (what == 6) r = cuCtxPopCurrent(&out);
    else if (what == 7) r = cuCtxSetCurrent(nullptr);
    else if (what == 8) r = cudaSetDevice(0);
    else if (what == 9) r = cuDevicePrimaryCtxRetain(&x, 0);
    else if (what == 10) r = cuDevicePrimaryCtxRelease(0);
    else if (what == 11) r = below(4) ? static_cast<int>(cuCtxSynchronize()) : static_cast<int>(cuDevicePrimaryCtxReset(0));
    else if (what == 12) r = cudaDeviceGetLimit(&v, cudaLimitStackSize);
    else r = below(3) ? static_cast<int>(cuCtxGetLimit(&v, CU_LIMIT_STACK_SIZE)) : static_cast<int>(cudaDeviceReset());
    printf("step %d: %u %d %s", step, what, r, name(out).c_str());
    show();
    printf("\n");
    CUcontext top = nullptr;
    int depth = 0;
    std::vector<CUcontext> all;
    while (cuCtxPopCurrent(&top) == CUDA_SUCCESS) { all.push_back(top); ++depth; }
    while (!all.empty()) {  // six at most
      if (--depth < 6) OK(cuCtxPushCurrent(all.back()));
      all.pop_back();
    }
  }
}
