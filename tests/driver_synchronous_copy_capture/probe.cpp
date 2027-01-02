// SPDX-License-Identifier: Apache-2.0
// Synchronous copies and sets while a stream records. All arguments are valid,
// and all buffers are small and alive. For each call it prints the result, the
// state of the recording, the result of its end, and whether bytes moved.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <thread>
#include <vector>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;
static CUdeviceptr from, to;
static unsigned char *host, plain[128];

struct Call {
  const char* name;
  std::function<int()> run;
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
  return {
      {"cuMemcpy", []() -> int { return cuMemcpy(to, from, 16); }},
      {"cuMemcpyHtoD", []() -> int { return cuMemcpyHtoD(to, host + 64, 16); }},
      {"cuMemcpyHtoD_plain", []() -> int { return cuMemcpyHtoD(to, plain + 64, 16); }},
      {"cuMemcpyDtoH", []() -> int { return cuMemcpyDtoH(host, from, 16); }},
      {"cuMemcpyDtoH_plain", []() -> int { return cuMemcpyDtoH(plain, from, 16); }},
      {"cuMemcpyDtoD", []() -> int { return cuMemcpyDtoD(to, from, 16); }},
      {"cuMemcpyPeer", []() -> int { return cuMemcpyPeer(to, ctx, from, ctx, 16); }},
      {"cuMemcpy2D", []() -> int { return cuMemcpy2D(&c2); }},
      {"cuMemcpy2DUnaligned", []() -> int { return cuMemcpy2DUnaligned(&c2); }},
      {"cuMemcpy3D", []() -> int { return cuMemcpy3D(&c3); }},
      {"cuMemsetD8", []() -> int { return cuMemsetD8(to, 1, 16); }},
      {"cuMemsetD16", []() -> int { return cuMemsetD16(to, 1, 8); }},
      {"cuMemsetD32", []() -> int { return cuMemsetD32(to, 1, 4); }},
      {"cuMemsetD2D8", []() -> int { return cuMemsetD2D8(to, 32, 1, 16, 2); }},
      {"cuMemsetD2D16", []() -> int { return cuMemsetD2D16(to, 32, 1, 8, 2); }},
      {"cuMemsetD2D32", []() -> int { return cuMemsetD2D32(to, 32, 1, 4, 2); }},
      {"cudaMemcpy", [t, f]() -> int { return cudaMemcpy(t, f, 16, cudaMemcpyDeviceToDevice); }},
      {"cudaMemcpy_to_device", [t]() -> int { return cudaMemcpy(t, plain + 64, 16, cudaMemcpyHostToDevice); }},
      {"cudaMemcpy_to_host", [f]() -> int { return cudaMemcpy(plain, f, 16, cudaMemcpyDefault); }},
      {"cudaMemcpy_host_to_host", []() -> int { return cudaMemcpy(plain, plain + 64, 16, cudaMemcpyHostToHost); }},
      {"cudaMemcpy2D", [t, f]() -> int { return cudaMemcpy2D(t, 32, f, 32, 16, 2, cudaMemcpyDeviceToDevice); }},
      {"cudaMemcpy3D", []() -> int { return cudaMemcpy3D(&r3); }},
      {"cudaMemcpyPeer", [t, f]() -> int { return cudaMemcpyPeer(t, 0, f, 0, 16); }},
      {"cudaMemset", [t]() -> int { return cudaMemset(t, 1, 16); }},
      {"cudaMemset2D", [t]() -> int { return cudaMemset2D(t, 32, 1, 16, 2); }},
      {"cudaMemset3D", []() -> int { return cudaMemset3D(r3.dstPtr, 1, r3.extent); }},
      {"cuMemcpyHtoD_nothing", []() -> int { return cuMemcpyHtoD(to, plain, 0); }},
      {"cuMemsetD8_nothing", []() -> int { return cuMemsetD8(to, 1, 0); }},
      {"cudaMemcpy_nothing", [t, f]() -> int { return cudaMemcpy(t, f, 0, cudaMemcpyDeviceToDevice); }},
      {"cudaMemcpy2D_nothing", [t, f]() -> int { return cudaMemcpy2D(t, 32, f, 32, 16, 0, cudaMemcpyDeviceToDevice); }},
      {"cudaMemset_nothing", [t]() -> int { return cudaMemset(t, 1, 0); }},
  };
}

static void reset() {
  OK(cuMemsetD8(from, 0x11, 64));
  OK(cuMemsetD8(to, 0x22, 64));
  memset(host, 0x33, 128);
  memset(plain, 0x33, 64);
  memset(plain + 64, 0x44, 64);
}
static bool changed() {
  OK(cuCtxSynchronize());
  unsigned char d[64];
  OK(cuMemcpyDtoH(d, to, 64));
  for (int i = 0; i < 64; ++i) if (d[i] != 0x22 || host[i] != 0x33 || plain[i] != 0x33) return true;
  return false;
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
  OK(cuMemAllocHost(reinterpret_cast<void**>(&host), 128));
  const std::vector<Call> all = calls();
  for (const Call& c : all) {
    printf("%s", c.name);
    for (unsigned int flags : {0u, unsigned{CU_STREAM_NON_BLOCKING}}) {
      for (int mode = 0; mode < 3; ++mode) {
        for (bool elsewhere : {false, true}) {
          reset();
          const CUstream s = begin(mode, flags);
          int r = -1;
          if (elsewhere) std::thread([&] { OK(cuCtxSetCurrent(ctx)); r = c.run(); }).join(); else r = c.run();
          printf(" %d/%d", r, status(s));
          const int e = end(s);
          printf("/%d%s", e, changed() ? "+" : "");
        }
      }
    }
    printf("\n");
  }
  // two recordings that the default stream waits for, and one that it does not
  for (int mode = 0; mode < 3; ++mode) {
    reset();
    const CUstream s[] = {begin(mode, 0), begin(mode, CU_STREAM_NON_BLOCKING), begin(mode, 0)};
    int r = cuMemsetD8(to, 1, 16);
    printf("several %d %d %d%d%d", mode, r, status(s[0]), status(s[1]), status(s[2]));
    printf(" again %d", cuMemsetD8(to, 1, 16));
    printf(" end %d", end(s[0]));
    printf(" still %d", cuMemsetD8(to, 1, 16));
    printf(" end %d", end(s[2]));
    printf(" then %d", cuMemsetD8(to, 1, 16));
    // End first, then look: the order of a function's arguments is not defined, and an x86 compiler takes them from the right.
    const int ended = end(s[1]);
    printf(" end %d changed %d\n", ended, changed());
  }
  return 0;
}
