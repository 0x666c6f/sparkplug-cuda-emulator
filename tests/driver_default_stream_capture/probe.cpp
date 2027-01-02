// SPDX-License-Identifier: Apache-2.0
// Asynchronous calls on the default stream while another stream records. All
// arguments are valid, and all buffers are small and alive. For each call it
// prints the result, the state of the recording, and whether bytes moved or a
// host function ran.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <thread>
#include <vector>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;
static CUdeviceptr from, to, managed;
static unsigned char* host;
static CUevent recorded, fresh, target;
static CUmemoryPool pool;
static CUstream idle;
static std::vector<CUdeviceptr> spare;  // allocations for the calls that free
static int hits;

static void CUDA_CB host_fn(void* p) { ++*static_cast<int*>(p); }
static void CUDA_CB callback(CUstream, CUresult, void* p) { ++*static_cast<int*>(p); }
static void rt_callback(cudaStream_t, cudaError_t, void* p) { ++*static_cast<int*>(p); }

struct Call {
  const char* name;
  bool waits;  // allocates, frees or waits: these have rules of their own on other streams
  std::function<int(CUstream)> run;
};

static std::vector<Call> calls() {
  static CUDA_MEMCPY2D c2{};
  c2.srcMemoryType = c2.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  c2.srcDevice = from;
  c2.dstDevice = to;
  c2.srcPitch = c2.dstPitch = 32;
  c2.WidthInBytes = 16;
  c2.Height = 2;
  static CUDA_MEMCPY3D c3{};
  c3.srcMemoryType = c3.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  c3.srcDevice = from;
  c3.dstDevice = to;
  c3.srcPitch = c3.dstPitch = 32;
  c3.srcHeight = c3.dstHeight = 2;
  c3.WidthInBytes = 16;
  c3.Height = 2;
  c3.Depth = 1;
  void* const f = reinterpret_cast<void*>(from);
  void* const t = reinterpret_cast<void*>(to);
  static cudaMemcpy3DParms r3{};
  r3.srcPtr = cudaPitchedPtr{f, 32, 16, 2};
  r3.dstPtr = cudaPitchedPtr{t, 32, 16, 2};
  r3.extent = cudaExtent{16, 2, 1};
  r3.kind = cudaMemcpyDeviceToDevice;
  const auto take = [] { const CUdeviceptr p = spare.back(); spare.pop_back(); return p; };
  using S = CUstream;
  return {
      {"cuMemcpyAsync", false, [](S s) -> int { return cuMemcpyAsync(to, from, 16, s); }},
      {"cuMemcpyHtoDAsync", false, [](S s) -> int { return cuMemcpyHtoDAsync(to, host + 64, 16, s); }},
      {"cuMemcpyDtoHAsync", false, [](S s) -> int { return cuMemcpyDtoHAsync(host, from, 16, s); }},
      {"cuMemcpyDtoDAsync", false, [](S s) -> int { return cuMemcpyDtoDAsync(to, from, 16, s); }},
      {"cuMemcpyPeerAsync", false, [](S s) -> int { return cuMemcpyPeerAsync(to, ctx, from, ctx, 16, s); }},
      {"cuMemcpy2DAsync", false, [](S s) -> int { return cuMemcpy2DAsync(&c2, s); }},
      {"cuMemcpy3DAsync", false, [](S s) -> int { return cuMemcpy3DAsync(&c3, s); }},
      {"cuMemsetD8Async", false, [](S s) -> int { return cuMemsetD8Async(to, 1, 16, s); }},
      {"cuMemsetD16Async", false, [](S s) -> int { return cuMemsetD16Async(to, 1, 8, s); }},
      {"cuMemsetD32Async", false, [](S s) -> int { return cuMemsetD32Async(to, 1, 4, s); }},
      {"cuMemsetD2D8Async", false, [](S s) -> int { return cuMemsetD2D8Async(to, 32, 1, 16, 2, s); }},
      {"cuMemsetD2D16Async", false, [](S s) -> int { return cuMemsetD2D16Async(to, 32, 1, 8, 2, s); }},
      {"cuMemsetD2D32Async", false, [](S s) -> int { return cuMemsetD2D32Async(to, 32, 1, 4, 2, s); }},
      {"cuStreamWriteValue32", false, [](S s) -> int { return cuStreamWriteValue32(s, to, 5, 0); }},
      {"cuStreamWaitValue32", false, [](S s) -> int { return cuStreamWaitValue32(s, from, 0, CU_STREAM_WAIT_VALUE_GEQ); }},
      {"cuStreamBatchMemOp", false, [](S s) -> int {
         CUstreamBatchMemOpParams p{};
         p.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
         p.writeValue.address = to;
         p.writeValue.value = 3;
         return cuStreamBatchMemOp(s, 1, &p, 0);
       }},
      {"cuLaunchHostFunc", false, [](S s) -> int { return cuLaunchHostFunc(s, host_fn, &hits); }},
      {"cuStreamAddCallback", false, [](S s) -> int { return cuStreamAddCallback(s, callback, &hits, 0); }},
      {"cuEventRecord", false, [](S s) -> int { return cuEventRecord(target, s); }},
      {"cuStreamWaitEvent", false, [](S s) -> int { return cuStreamWaitEvent(s, recorded, 0); }},
      {"cuStreamWaitEvent_fresh", false, [](S s) -> int { return cuStreamWaitEvent(s, fresh, 0); }},
      {"cuMemPrefetchAsync", false, [](S s) -> int {
         CUmemLocation l{};
         l.type = CU_MEM_LOCATION_TYPE_DEVICE;
         return cuMemPrefetchAsync(managed, 4096, l, 0, s);
       }},
      {"cuMemAllocAsync", true, [](S s) -> int { CUdeviceptr p; return cuMemAllocAsync(&p, 64, s); }},
      {"cuMemAllocFromPoolAsync", true, [](S s) -> int { CUdeviceptr p; return cuMemAllocFromPoolAsync(&p, 64, pool, s); }},
      {"cuMemFreeAsync", true, [take](S s) -> int { return cuMemFreeAsync(take(), s); }},
      {"cuStreamSynchronize", true, [](S s) -> int { return cuStreamSynchronize(s); }},
      {"cuStreamQuery", true, [](S s) -> int { return cuStreamQuery(s); }},
      {"cudaMemcpyAsync", false, [t, f](S s) -> int { return cudaMemcpyAsync(t, f, 16, cudaMemcpyDeviceToDevice, s); }},
      {"cudaMemcpy2DAsync", false, [t, f](S s) -> int { return cudaMemcpy2DAsync(t, 32, f, 32, 16, 2, cudaMemcpyDeviceToDevice, s); }},
      {"cudaMemcpy3DAsync", false, [](S s) -> int { return cudaMemcpy3DAsync(&r3, s); }},
      {"cudaMemsetAsync", false, [t](S s) -> int { return cudaMemsetAsync(t, 1, 16, s); }},
      {"cudaMemset2DAsync", false, [t](S s) -> int { return cudaMemset2DAsync(t, 32, 1, 16, 2, s); }},
      {"cudaMemset3DAsync", false, [](S s) -> int { return cudaMemset3DAsync(r3.dstPtr, 1, r3.extent, s); }},
      {"cudaLaunchHostFunc", false, [](S s) -> int { return cudaLaunchHostFunc(s, host_fn, &hits); }},
      {"cudaStreamAddCallback", false, [](S s) -> int { return cudaStreamAddCallback(s, rt_callback, &hits, 0); }},
      {"cudaEventRecord", false, [](S s) -> int { return cudaEventRecord(target, s); }},
      {"cudaStreamWaitEvent", false, [](S s) -> int { return cudaStreamWaitEvent(s, recorded, 0); }},
      {"cudaMemPrefetchAsync", false, [](S s) -> int {
         cudaMemLocation l{};
         l.type = cudaMemLocationTypeDevice;
         return cudaMemPrefetchAsync(reinterpret_cast<void*>(managed), 4096, l, 0, s);
       }},
      {"cudaMallocAsync", true, [](S s) -> int { void* p; return cudaMallocAsync(&p, 64, s); }},
      {"cudaFreeAsync", true, [take](S s) -> int { return cudaFreeAsync(reinterpret_cast<void*>(take()), s); }},
      {"cudaStreamSynchronize", true, [](S s) -> int { return cudaStreamSynchronize(s); }},
      {"cudaStreamQuery", true, [](S s) -> int { return cudaStreamQuery(s); }},
  };
}

static void reset() {
  OK(cuMemsetD8(from, 0x11, 64));
  OK(cuMemsetD8(to, 0x22, 64));
  memset(host, 0x33, 128);
  hits = 0;
}
static bool changed() {
  OK(cuCtxSynchronize());
  unsigned char d[64], h[64];
  OK(cuMemcpyDtoH(d, to, 64));
  memcpy(h, host, 64);
  for (int i = 0; i < 64; ++i) if (d[i] != 0x22 || h[i] != 0x33) return true;
  return hits != 0;
}
static CUstream begin(int mode, unsigned int flags) {
  CUstream s;
  OK(cuStreamCreate(&s, flags));
  OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
  return s;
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
  OK(cuStreamDestroy(s));
  return r;
}

int main() {
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuMemAlloc(&from, 64));
  OK(cuMemAlloc(&to, 64));
  OK(cuMemAllocManaged(&managed, 4096, CU_MEM_ATTACH_GLOBAL));
  OK(cuMemsetD8(managed, 0, 4096));
  OK(cuMemAllocHost(reinterpret_cast<void**>(&host), 128));
  OK(cuStreamCreate(&idle, 0));
  for (CUevent* e : {&recorded, &fresh, &target}) OK(cuEventCreate(e, 0));
  OK(cuEventRecord(recorded, idle));
  OK(cuDeviceGetDefaultMemPool(&pool, 0));
  spare.resize(16);
  for (CUdeviceptr& p : spare) OK(cuMemAllocAsync(&p, 64, idle));
  OK(cuStreamSynchronize(idle));

  const std::vector<Call> all = calls();
  for (const Call& c : all) {
    printf("%s", c.name);
    int column = 0;
    for (CUstream s : {CUstream{nullptr}, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD, idle}) {
      for (unsigned int flags : {0u, unsigned{CU_STREAM_NON_BLOCKING}}) {
        if (c.waits && (flags != 0 || column > 1)) continue;
        for (int mode = 0; mode < 3; ++mode) {
          reset();
          const CUstream recording = begin(mode, flags);
          const int r = c.run(s);
          printf(" %d/%d", r, status(recording));
          const int e = end(recording);
          printf("/%d%s", e, changed() ? "+" : "");
        }
      }
      ++column;
    }
    printf("\n");
  }

  // several recordings, a call from another thread, and calls after an error and after the end
  for (int mode = 0; mode < 3; ++mode) {
    for (bool elsewhere : {false, true}) {
      reset();
      const CUstream s[] = {begin(mode, 0), begin(mode, CU_STREAM_NON_BLOCKING), begin(mode, 0)};
      int r = -1;
      const auto set = [&] { r = cuMemsetD8Async(to, 1, 16, nullptr); };
      if (elsewhere) std::thread([&] { OK(cuCtxSetCurrent(ctx)); set(); }).join(); else set();
      printf("several %d %d %d %d%d%d", mode, elsewhere, r, status(s[0]), status(s[1]), status(s[2]));
      set();
      printf(" again %d", r);
      printf(" end %d", end(s[0]));
      set();
      printf(" still %d", r);
      printf(" end %d", end(s[2]));
      set();
      printf(" then %d", r);
      printf(" end %d", end(s[1]));
      printf(" changed %d\n", changed());
    }
  }
  return 0;
}
