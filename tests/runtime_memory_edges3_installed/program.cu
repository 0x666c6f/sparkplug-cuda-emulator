// SPDX-License-Identifier: Apache-2.0
// Runtime memory edge cases on a GB10, part 3: cudaMallocPitch, cudaMallocHost, cudaHostAlloc, cudaMemGetInfo, cudaPointerGetAttributes,
// cudaMemset2D and cudaMemcpy2D called from a host callback and beside a stream recording (global, thread-local, relaxed), pinned memory
// freed twice or by an interior pointer, mapped and registered host memory, and pointer attributes after cudaDeviceReset.
// Each call is in its own statement. No address is printed. nvcc -std=c++17 -arch=sm_121a program.cu
// --wrong (emulator controls only): one call in each part is changed, so each part must differ.
#include <cuda_runtime.h>
#if !defined(__CUDACC__)
#include <last_error.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

static int wrong = 0;
static void* dev = nullptr;
static size_t dev_pitch = 0;
static unsigned char host_rows[4 * 512];

enum Op { kPitch, kMallocHost, kHostAlloc, kInfo, kAttributes, kSet2D, kCopy2D, kOps };
static const char* op_name[] = {"cudaMallocPitch", "cudaMallocHost", "cudaHostAlloc", "cudaMemGetInfo", "cudaPointerGetAttributes",
                                "cudaMemset2D", "cudaMemcpy2D"};

static int run(int op) {
  void* p = nullptr;
  size_t pitch = 0;
  int e = 0;
  if (op == kPitch) e = int(cudaMallocPitch(&p, &pitch, 100, 2));
  if (op == kMallocHost) e = int(cudaMallocHost(&p, 64));
  if (op == kHostAlloc) e = int(cudaHostAlloc(&p, 64, cudaHostAllocMapped));
  if (op == kInfo) {
    size_t f = 0, t = 0;
    e = int(cudaMemGetInfo(&f, &t));
  }
  if (op == kAttributes) {
    cudaPointerAttributes a;
    e = int(cudaPointerGetAttributes(&a, dev));
  }
  if (op == kSet2D) e = int(cudaMemset2D(dev, dev_pitch, 1, 64, 2));
  if (op == kCopy2D) e = int(cudaMemcpy2D(dev, dev_pitch, host_rows, 512, 64, 2, cudaMemcpyHostToDevice));
  if (e == 0 && p) {
    if (op == kPitch) cudaFree(p);
    else cudaFreeHost(p);
  }
  return e;
}

static int in_callback[kOps];
static void CUDART_CB callback(void*) {
  for (int op = 0; op < kOps; ++op) in_callback[op] = run(op);
}

static void callback_part() {
  cudaStream_t s = nullptr;
  cudaStreamCreate(&s);
  memset(in_callback, 0x7f, sizeof in_callback);
  const int e = int(cudaLaunchHostFunc(s, callback, nullptr));
  const int y = int(cudaStreamSynchronize(s));
  const int l = int(cudaGetLastError());
  printf("callback3 launch %d, sync %d, last %d\n", e, y, l);
  for (int op = 0; op < kOps; ++op) {
    const int shown = wrong && op == kInfo ? 0 : in_callback[op];
    printf("callback3 %s: error %d\n", op_name[op], shown);
  }
  cudaStreamDestroy(s);
}

static void capture_part() {
  for (int mode = 0; mode < 3; ++mode) {
    for (int op = 0; op < kOps; ++op) {
      if (op == kSet2D || op == kCopy2D) continue;  // the capture of copies and sets is lane 6's (#1254)
      cudaStream_t s = nullptr;
      cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
      cudaStreamBeginCapture(s, cudaStreamCaptureMode(mode));
      const int e = wrong && mode == 2 && op == kPitch ? 900 : run(op);
      cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(s, &st);
      cudaGraph_t g = nullptr;
      const int end = int(cudaStreamEndCapture(s, &g));
      if (g) cudaGraphDestroy(g);
      const int l = int(cudaGetLastError());
      printf("capture3 mode %d %s: error %d, status %d, end %d, last %d\n", mode, op_name[op], e, int(st), end, l);
      cudaStreamDestroy(s);
    }
  }
}

static void host_part() {
  void* p = nullptr;
  cudaMallocHost(&p, 4096);
  const int interior = int(cudaFreeHost((char*)p + (wrong ? 0 : 64)));
  const int li = int(cudaGetLastError());
  printf("host3 free host interior: error %d, last %d\n", interior, li);
  unsigned flags = 99;
  const int fi = int(cudaHostGetFlags(&flags, (char*)p + 100));
  printf("host3 get flags interior: error %d, value %u\n", fi, fi ? 0u : flags);
  const int first = int(cudaFreeHost(p));
  const int second = int(cudaFreeHost(p));
  const int ls = int(cudaGetLastError());
  printf("host3 free host twice: %d then %d, last %d\n", first, second, ls);
  void* mapped = nullptr;
  cudaHostAlloc(&mapped, 4096, cudaHostAllocMapped);
  void* dptr = (void*)1;
  const int g1 = int(cudaHostGetDevicePointer(&dptr, mapped, 1));
  const int l1 = int(cudaGetLastError());
  printf("host3 device pointer flags 1: error %d, last %d, pointer %s\n", g1, l1, dptr == (void*)1 ? "kept" : dptr ? "set" : "null");
  void* dinterior = nullptr;
  const int g2 = int(cudaHostGetDevicePointer(&dinterior, (char*)mapped + 100, 0));
  printf("host3 device pointer interior: error %d, offset %lld\n", g2, g2 ? 0ll : (long long)((char*)dinterior - (char*)mapped));
  cudaPointerAttributes a;
  memset(&a, 0, sizeof a);
  const int pa = int(cudaPointerGetAttributes(&a, dinterior));
  printf("host3 attributes of the device pointer: error %d, type %d, device %d, host pointer %lld\n", pa, int(a.type), a.device,
         a.hostPointer ? (long long)((char*)a.hostPointer - (char*)mapped) : -1ll);
  // a 2D copy out of registered heap memory, by cudaMemcpyDefault
  unsigned char* heap = (unsigned char*)aligned_alloc(4096, 8192);
  for (int i = 0; i < 8192; ++i) heap[i] = (unsigned char)(i * 3);
  const int reg = int(cudaHostRegister(heap, 8192, cudaHostRegisterDefault));
  void* d = nullptr;
  size_t pitch = 0;
  cudaMallocPitch(&d, &pitch, 200, 4);
  cudaMemset2D(d, pitch, 0, 200, 4);
  const int c = int(cudaMemcpy2D(d, pitch, heap + 10, 300, 150, 4, cudaMemcpyDefault));
  unsigned char back[4 * 200];
  cudaMemcpy2D(back, 200, d, pitch, 200, 4, cudaMemcpyDefault);
  unsigned h = 2166136261u;
  for (unsigned char b : back) h = (h ^ b) * 16777619u;
  printf("host3 registered copy: register %d, copy %d, bytes %08x\n", reg, c, h);
  cudaHostUnregister(heap);
  free(heap);
  cudaFree(d);
  cudaFreeHost(mapped);
  cudaGetLastError();
}

static void reset_part() {
  void* d = nullptr;
  cudaMalloc(&d, 4096);
  void* h = nullptr;
  cudaMallocHost(&h, 4096);
  void* m = nullptr;
  cudaMallocManaged(&m, 4096);
  const int r = wrong ? 0 : int(cudaDeviceReset());
  printf("reset3 reset: error %d\n", r);
  for (void* p : {d, h, m}) {
    cudaPointerAttributes a;
    memset(&a, 0, sizeof a);
    const int e = int(cudaPointerGetAttributes(&a, p));
    printf("reset3 attributes %s: error %d, type %d, device %d\n", p == d ? "device" : p == h ? "pinned" : "managed", e, int(a.type), a.device);
  }
  size_t f = 0, t = 0;
  const int mi = int(cudaMemGetInfo(&f, &t));
  printf("reset3 info: error %d, total %zu\n", mi, t);
}

int main(int argc, char** argv) {
  wrong = argc > 1 && !strcmp(argv[1], "--wrong");
  cudaFree(nullptr);
  cudaMallocPitch(&dev, &dev_pitch, 256, 2);
  callback_part();
  capture_part();
  host_part();
  reset_part();
  const int l = int(cudaGetLastError());
  printf("end3: last %d\n", l);
  return 0;
}
