// SPDX-License-Identifier: Apache-2.0
// Driver calls that are not stream work, made while a stream records: pools, host registration, module unload,
// advice, graph exec destroy and attach. For each call and each recording mode (global, thread-local, relaxed), made
// on the recording thread or on another one, it prints the result, the state of the recording, the result of its end
// and whether the call took effect. Then each call once with a bad argument, calls that do not touch a recording, and
// cuCtxSynchronize with recordings in two contexts. One source for nvcc and the emulator.
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;
static CUdevice dev;
static CUstream idle;
static std::string note;  // an address that no handle has

static const char kPtx[] =
    ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry probe_kernel()\n{\n ret;\n}\n";

static CUmemoryPool new_pool() {
  CUmemPoolProps p{};
  p.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = 0;
  CUmemoryPool pool = nullptr;
  OK(cuMemPoolCreate(&pool, &p));
  return pool;
}
static bool pool_alive(CUmemoryPool pool) {
  cuuint64_t v = 0;
  return cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &v) == CUDA_SUCCESS;
}
static bool registered(void* p) {
  unsigned int f = 0;
  return cuMemHostGetFlags(&f, p) == CUDA_SUCCESS;
}
static CUgraphExec new_exec() {
  CUgraph g = nullptr;
  CUgraphNode n = nullptr;
  CUgraphExec e = nullptr;
  OK(cuGraphCreate(&g, 0));
  OK(cuGraphAddEmptyNode(&n, g, nullptr, 0));
  OK(cuGraphInstantiate(&e, g, 0));
  OK(cuGraphDestroy(g));
  return e;
}

struct Call {
  const char* name;
  std::function<void()> before;  // not while the stream records
  std::function<int()> run;      // the call
  std::function<std::string()> check;  // after the recording: what the call did
  std::function<void()> after;         // then clean up
};

alignas(4096) static unsigned char host[2][4096];
static CUmemoryPool pool;
static CUmodule module;
static CUgraphExec exec;
static CUdeviceptr managed;
static CUmemoryPool made;
static cuuint64_t value;
static CUmodule loaded;
static CUdeviceptr reserved;
static CUstream created;

static std::vector<Call> calls() {
  return {
      {"cuMemHostRegister", [] {}, [] { return static_cast<int>(cuMemHostRegister(host[0], sizeof host[0], 0)); },
       [] { return std::string(registered(host[0]) ? "registered" : "not"); },
       [] { if (registered(host[0])) OK(cuMemHostUnregister(host[0])); }},
      {"cuMemHostUnregister", [] { OK(cuMemHostRegister(host[1], sizeof host[1], 0)); },
       [] { return static_cast<int>(cuMemHostUnregister(host[1])); },
       [] { return std::string(registered(host[1]) ? "registered" : "not"); },
       [] { if (registered(host[1])) OK(cuMemHostUnregister(host[1])); }},
      {"cuMemPoolCreate", [] { made = reinterpret_cast<CUmemoryPool>(&note); }, [] {
         CUmemPoolProps p{};
         p.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
         p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
         p.location.id = 0;
         return static_cast<int>(cuMemPoolCreate(&made, &p));
       }, [] { return std::string(!made ? "null" : made == reinterpret_cast<CUmemoryPool>(&note) ? "kept" : "new"); },
       [] { if (made && made != reinterpret_cast<CUmemoryPool>(&note)) OK(cuMemPoolDestroy(made)); }},
      {"cuMemPoolDestroy", [] { pool = new_pool(); }, [] { return static_cast<int>(cuMemPoolDestroy(pool)); },
       [] { return std::string(pool_alive(pool) ? "alive" : "gone"); },
       [] { if (pool_alive(pool)) OK(cuMemPoolDestroy(pool)); }},
      {"cuMemPoolTrimTo", [] { pool = new_pool(); }, [] { return static_cast<int>(cuMemPoolTrimTo(pool, 0)); },
       [] { return std::string(pool_alive(pool) ? "alive" : "gone"); }, [] { OK(cuMemPoolDestroy(pool)); }},
      {"cuMemPoolGetAttribute", [] { pool = new_pool(); value = 77; },
       [] { return static_cast<int>(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &value)); },
       [] { return std::string(value == 77 ? "kept" : "written"); }, [] { OK(cuMemPoolDestroy(pool)); }},
      {"cuMemPoolSetAttribute", [] { pool = new_pool(); value = 4096; },
       [] { return static_cast<int>(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &value)); },
       [] {
         cuuint64_t v = 0;
         OK(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &v));
         return std::string(v == 4096 ? "set" : "unset");
       }, [] { OK(cuMemPoolDestroy(pool)); }},
      {"cuDeviceSetMemPool", [] { pool = new_pool(); }, [] { return static_cast<int>(cuDeviceSetMemPool(dev, pool)); },
       [] {
         CUmemoryPool now = nullptr;
         OK(cuDeviceGetMemPool(&now, dev));
         return std::string(now == pool ? "set" : "unset");
       }, [] {
         CUmemoryPool def = nullptr;
         OK(cuDeviceGetDefaultMemPool(&def, dev));
         OK(cuDeviceSetMemPool(dev, def));
         OK(cuMemPoolDestroy(pool));
       }},
      {"cuModuleUnload", [] { OK(cuModuleLoadData(&module, kPtx)); }, [] { return static_cast<int>(cuModuleUnload(module)); },
       [] {
         CUfunction f = nullptr;
         return std::string(cuModuleGetFunction(&f, module, "probe_kernel") == CUDA_SUCCESS ? "loaded" : "unloaded");
       }, [] {
         CUfunction f = nullptr;
         if (cuModuleGetFunction(&f, module, "probe_kernel") == CUDA_SUCCESS) OK(cuModuleUnload(module));
       }},
      {"cuMemAdvise", [] { OK(cuMemAllocManaged(&managed, 4096, CU_MEM_ATTACH_GLOBAL)); }, [] {
         CUmemLocation where{};
         where.type = CU_MEM_LOCATION_TYPE_DEVICE;
         where.id = 0;
         return static_cast<int>(cuMemAdvise(managed, 4096, CU_MEM_ADVISE_SET_READ_MOSTLY, where));
       }, [] {
         int v = 9;
         OK(cuMemRangeGetAttribute(&v, 4, CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, managed, 4096));
         return std::string(v ? "advised" : "not");
       }, [] { OK(cuMemFree(managed)); }},
      {"cuGraphExecDestroy", [] { exec = new_exec(); }, [] { return static_cast<int>(cuGraphExecDestroy(exec)); },
       [] {
         cuuint64_t f = 0;
         return std::string(cuGraphExecGetFlags(exec, &f) == CUDA_SUCCESS ? "alive" : "gone");
       }, [] {
         cuuint64_t f = 0;
         if (cuGraphExecGetFlags(exec, &f) == CUDA_SUCCESS) OK(cuGraphExecDestroy(exec));
       }},
      {"cuStreamAttachMemAsync", [] { OK(cuMemAllocManaged(&managed, 4096, CU_MEM_ATTACH_GLOBAL)); },
       [] { return static_cast<int>(cuStreamAttachMemAsync(idle, managed, 0, CU_MEM_ATTACH_SINGLE)); },
       [] { return std::string("-"); }, [] { OK(cuStreamSynchronize(idle)); OK(cuMemFree(managed)); }},
      // These do not touch a recording (gate 2116).
      {"cuModuleLoadData", [] { loaded = nullptr; }, [] { return static_cast<int>(cuModuleLoadData(&loaded, kPtx)); },
       [] { return std::string(loaded ? "new" : "null"); }, [] { if (loaded) OK(cuModuleUnload(loaded)); }},
      {"cuMemAddressReserve", [] { reserved = 0; }, [] { return static_cast<int>(cuMemAddressReserve(&reserved, 2 << 20, 0, 0, 0)); },
       [] { return std::string(reserved ? "new" : "null"); }, [] { if (reserved) OK(cuMemAddressFree(reserved, 2 << 20)); }},
      {"cuStreamCreate", [] { created = nullptr; }, [] { return static_cast<int>(cuStreamCreate(&created, 0)); },
       [] { return std::string(created ? "new" : "null"); }, [] { if (created) OK(cuStreamDestroy(created)); }},
  };
}

// The same calls with one bad argument: is the recording ended before the arguments are looked at?
static std::vector<std::pair<const char*, std::function<int()>>> bad_calls() {
  return {
      {"cuMemHostRegister_null", [] { return static_cast<int>(cuMemHostRegister(nullptr, 4096, 0)); }},
      {"cuMemHostUnregister_unknown", [] { return static_cast<int>(cuMemHostUnregister(host[0])); }},
      {"cuMemPoolCreate_null", [] { return static_cast<int>(cuMemPoolCreate(nullptr, nullptr)); }},
      {"cuMemPoolDestroy_null", [] { return static_cast<int>(cuMemPoolDestroy(nullptr)); }},
      {"cuMemPoolTrimTo_null", [] { return static_cast<int>(cuMemPoolTrimTo(nullptr, 0)); }},
      {"cuMemPoolGetAttribute_null", [] { return static_cast<int>(cuMemPoolGetAttribute(nullptr, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, nullptr)); }},
      {"cuMemPoolSetAttribute_null", [] { return static_cast<int>(cuMemPoolSetAttribute(nullptr, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, nullptr)); }},
      {"cuDeviceSetMemPool_null", [] { return static_cast<int>(cuDeviceSetMemPool(dev, nullptr)); }},
      {"cuModuleUnload_null", [] { return static_cast<int>(cuModuleUnload(nullptr)); }},
      {"cuMemAdvise_null", [] {
         CUmemLocation where{};
         where.type = CU_MEM_LOCATION_TYPE_DEVICE;
         return static_cast<int>(cuMemAdvise(0, 4096, CU_MEM_ADVISE_SET_READ_MOSTLY, where));
       }},
      {"cuGraphExecDestroy_null", [] { return static_cast<int>(cuGraphExecDestroy(nullptr)); }},
      {"cuStreamAttachMemAsync_null", [] { return static_cast<int>(cuStreamAttachMemAsync(idle, 0, 0, CU_MEM_ATTACH_SINGLE)); }},
  };
}

static int status(CUstream s) {
  CUstreamCaptureStatus st;
  OK(cuStreamIsCapturing(s, &st));
  return st;
}
static int end(CUstream s) {
  CUgraph g = nullptr;
  const int r = cuStreamEndCapture(s, &g);
  if (!r) OK(cuGraphDestroy(g));
  return r;
}
static int on(bool elsewhere, const std::function<int()>& f) {
  int r = -1;
  if (elsewhere) {
    std::thread([&] { OK(cuCtxSetCurrent(ctx)); r = f(); }).join();
  } else {
    r = f();
  }
  return r;
}

int main() {
  OK(cuInit(0));
  OK(cuDeviceGet(&dev, 0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuStreamCreate(&idle, CU_STREAM_NON_BLOCKING));
  for (const Call& c : calls()) {
    printf("%s", c.name);
    c.before();
    const int outside = c.run();
    printf(" outside %d:%s", outside, c.check().c_str());
    c.after();
    for (int mode = 0; mode < 3; ++mode) {
      for (bool elsewhere : {false, true}) {
        c.before();
        CUstream s;
        OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
        const int r = on(elsewhere, c.run);
        const int st = status(s);
        const int e = end(s);
        printf(" %d/%d/%d:%s", r, st, e, c.check().c_str());
        OK(cuStreamDestroy(s));
        c.after();
      }
    }
    printf("\n");
  }
  for (const auto& [name, run] : bad_calls()) {
    CUstream s;
    OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    OK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    const int r = run();
    const int st = status(s);
    const int e = end(s);
    const int outside = run();
    printf("%s %d/%d/%d outside %d\n", name, r, st, e, outside);
    OK(cuStreamDestroy(s));
  }
  // cuCtxSynchronize with a recording in each of two contexts: which ones does it end?
  CUcontext other = nullptr;
  CUctxCreateParams params{};
  OK(cuCtxCreate(&other, &params, 0, dev));  // now current
  for (int current = 0; current < 2; ++current) {
    for (int mode = 0; mode < 3; ++mode) {
      CUstream s[2];
      OK(cuCtxSetCurrent(ctx));
      OK(cuStreamCreate(&s[0], CU_STREAM_NON_BLOCKING));
      OK(cuStreamBeginCapture(s[0], static_cast<CUstreamCaptureMode>(mode)));
      OK(cuCtxSetCurrent(other));
      OK(cuStreamCreate(&s[1], CU_STREAM_NON_BLOCKING));
      OK(cuStreamBeginCapture(s[1], static_cast<CUstreamCaptureMode>(mode)));
      OK(cuCtxSetCurrent(current ? other : ctx));
      const int r = cuCtxSynchronize();
      const int st0 = status(s[0]);
      const int st1 = status(s[1]);
      OK(cuCtxSetCurrent(ctx));
      const int e0 = end(s[0]);
      OK(cuCtxSetCurrent(other));
      const int e1 = end(s[1]);
      printf("cuCtxSynchronize current %d mode %d %d %d%d end %d %d\n", current, mode, r, st0, st1, e0, e1);
      OK(cuCtxSetCurrent(ctx));
      OK(cuStreamDestroy(s[0]));
      OK(cuCtxSetCurrent(other));
      OK(cuStreamDestroy(s[1]));
    }
  }
  OK(cuCtxSetCurrent(ctx));
  OK(cuCtxDestroy(other));
  return 0;
}
