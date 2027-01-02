// SPDX-License-Identifier: Apache-2.0
// Runtime memory edge cases on a GB10: cudaMallocPitch extents and pitches, cudaMemcpy2D, cudaMemset2D, cudaMemset3D and
// cudaMemcpy3D limits with the bytes they leave, cudaMemGetInfo outputs, cudaPointerGetAttributes for each kind of memory,
// and cudaMallocHost/cudaHostAlloc flags. No address is printed: pointers are shown relative to their allocation.
// nvcc -std=c++17 -arch=sm_121a program.cu; the emulator builds the same file as C++ against its installed package.
// --wrong (emulator controls only): one size, pitch, value or flag in each part is changed, so each part must differ.
#include <cuda_runtime.h>
#if !defined(__CUDACC__)
#include <last_error.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

static int wrong = 0;

static void rel(char* out, size_t n, const void* p, const void* base) {
  if (!p) snprintf(out, n, "null");
  else if (!base) snprintf(out, n, "set");
  else snprintf(out, n, "%+lld", (long long)((const char*)p - (const char*)base));
}

static unsigned digest(const unsigned char* b, size_t n) {
  unsigned h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 16777619u;
  return h;
}

static void pitch_part() {
  const size_t widths[] = {1, 31, 32, 511, 512, 513, 4096, 0};
  const size_t heights[] = {1, 3, 0};
  for (size_t w : widths) for (size_t h : heights) {
    void* p = (void*)1; size_t pitch = 777;
    const int e = cudaMallocPitch(&p, &pitch, w + (wrong && w == 4096), h); const int l = cudaGetLastError();
    printf("pitch %zu x %zu: error %d, last %d, pitch %zu, pointer %s\n", w, h, e, l, pitch, p ? "set" : "null");
    if (e == 0 && p) cudaFree(p);
  }
  size_t pitch = 777; void* p = (void*)1;
  LAST("pitch null pointer", cudaMallocPitch(nullptr, &pitch, 64, 2));
  LAST("pitch null pitch", cudaMallocPitch(&p, nullptr, 64, 2));
  const size_t huge[][2] = {{SIZE_MAX, 1}, {size_t(1) << 40, size_t(1) << 40}, {size_t(1) << 20, size_t(1) << 30}, {1, SIZE_MAX}};
  for (auto& wh : huge) {
    p = (void*)1; pitch = 777;
    const int e = cudaMallocPitch(&p, &pitch, wh[0], wh[1]); const int l = cudaGetLastError();
    printf("pitch huge %zu x %zu: error %d, last %d, pitch %zu, pointer %s\n", wh[0], wh[1], e, l, pitch, p ? "set" : "null");
    if (e == 0 && p) cudaFree(p);
  }
}

// A 4-row pitched device buffer of 512-byte rows, filled with a pattern through the host.
static const size_t kRow = 512, kRows = 4;
static unsigned char host_a[kRow * kRows], host_b[kRow * kRows];
static void pattern(unsigned char* b, size_t n, unsigned seed) { for (size_t i = 0; i < n; ++i) b[i] = (unsigned char)(i * 7 + seed); }

static void copy2d_part() {
  void* d = nullptr; size_t pitch = 0;
  cudaMallocPitch(&d, &pitch, 300, kRows);
  printf("copy2d buffer pitch %zu\n", pitch);
  struct Case { const char* name; size_t dpitch, spitch, width, height; int kind; };
  const Case cases[] = {
    {"h2d full", 0, kRow, 300, kRows, cudaMemcpyHostToDevice},
    {"h2d width equals pitch", 0, 300, 300, 2, cudaMemcpyHostToDevice},
    {"h2d spitch below width", 0, 299, 300, 2, cudaMemcpyHostToDevice},
    {"h2d dpitch below width", 299, kRow, 300, 2, cudaMemcpyHostToDevice},
    {"h2d width above pitch", 0, kRow, 513, 2, cudaMemcpyHostToDevice},
    {"h2d width 0", 0, kRow, 0, 2, cudaMemcpyHostToDevice},
    {"h2d height 0", 0, kRow, 300, 0, cudaMemcpyHostToDevice},
    {"h2d height 1 small pitch", 1, 1, 300, 1, cudaMemcpyHostToDevice},
    {"kind 7", 0, kRow, 300, 2, 7},
    {"kind 7 width 0", 0, kRow, 0, 2, 7},
    {"kind -1", 0, kRow, 300, 2, -1},
    {"default kind", 0, kRow, 300, 2, cudaMemcpyDefault},
    {"wrong direction d2h", 0, kRow, 300, 2, cudaMemcpyDeviceToHost},
    {"h2h kind", 0, kRow, 300, 2, cudaMemcpyHostToHost},
  };
  for (const Case& c : cases) {
    pattern(host_a, sizeof host_a, 3);
    cudaMemset2D(d, pitch, 0xee, 300, kRows); cudaDeviceSynchronize(); cudaGetLastError();
    const size_t dp = c.dpitch ? c.dpitch : pitch;
    const int e = cudaMemcpy2D(d, dp, host_a, c.spitch + (wrong && c.spitch == 299), c.width, c.height, cudaMemcpyKind(c.kind));
    const int l = cudaGetLastError();
    memset(host_b, 0, sizeof host_b);
    cudaMemcpy2D(host_b, kRow, d, pitch, 300, kRows, cudaMemcpyDeviceToHost); cudaGetLastError();
    printf("copy2d %s: error %d, last %d, rows %08x\n", c.name, e, l, digest(host_b, sizeof host_b));
  }
  LAST("copy2d null destination", cudaMemcpy2D(nullptr, pitch, host_a, kRow, 300, 2, cudaMemcpyHostToDevice));
  LAST("copy2d null source", cudaMemcpy2D(d, pitch, nullptr, kRow, 300, 2, cudaMemcpyHostToDevice));
  LAST("copy2d null both width 0", cudaMemcpy2D(nullptr, 0, nullptr, 0, 0, 0, cudaMemcpyHostToDevice));
  // host to host with pitches
  pattern(host_a, sizeof host_a, 9); memset(host_b, 0x55, sizeof host_b);
  LAST("copy2d host to host", cudaMemcpy2D(host_b, kRow, host_a + 5, 100, 64 + (wrong ? 1 : 0), 4, cudaMemcpyHostToHost));
  printf("copy2d host to host bytes %08x\n", digest(host_b, sizeof host_b));
  // device to device between two pitched buffers
  void* d2 = nullptr; size_t pitch2 = 0; cudaMallocPitch(&d2, &pitch2, 100, kRows);
  cudaMemset2D(d2, pitch2, 0x11, 100, kRows);
  pattern(host_a, sizeof host_a, 1);
  cudaMemcpy2D(d, pitch, host_a, kRow, 300, kRows, cudaMemcpyHostToDevice);
  LAST("copy2d device to device", cudaMemcpy2D(d2, pitch2, (char*)d + 7, pitch, 90, 3, cudaMemcpyDeviceToDevice));
  memset(host_b, 0, sizeof host_b);
  cudaMemcpy2D(host_b, kRow, d2, pitch2, 100, kRows, cudaMemcpyDeviceToHost);
  printf("copy2d device to device bytes %08x\n", digest(host_b, sizeof host_b));
  cudaFree(d2); cudaFree(d);
}

static void set2d_part() {
  void* d = nullptr; size_t pitch = 0;
  cudaMallocPitch(&d, &pitch, 300, kRows);
  struct Case { const char* name; size_t pitch, width, height; int value; };
  const Case cases[] = {
    {"full", 0, 300, kRows, 0x5a}, {"value 0x1ff", 0, 300, kRows, 0x1ff}, {"value -1", 0, 300, 2, -1},
    {"width 0", 0, 0, kRows, 0x33}, {"height 0", 0, 300, 0, 0x33}, {"pitch below width", 299, 300, 2, 0x33},
    {"pitch equals width", 300, 300, 2, 0x44}, {"width above pitch", 0, 513, 2, 0x33}, {"height 1 pitch 1", 1, 300, 1, 0x66},
    {"part of rows", 0, 17, 3, 0x77},
  };
  for (const Case& c : cases) {
    cudaMemset2D(d, pitch, 0, pitch, kRows); cudaDeviceSynchronize(); cudaGetLastError();
    const int e = cudaMemset2D(d, c.pitch ? c.pitch : pitch, c.value + (wrong && c.value == 0x1ff), c.width, c.height);
    const int l = cudaGetLastError(); const int s = cudaDeviceSynchronize(); cudaGetLastError();
    memset(host_b, 0, sizeof host_b);
    cudaMemcpy(host_b, d, pitch * kRows, cudaMemcpyDeviceToHost); cudaGetLastError();
    printf("set2d %s: error %d, last %d, sync %d, bytes %08x\n", c.name, e, l, s, digest(host_b, pitch * kRows));
  }
  LAST("set2d null pointer", cudaMemset2D(nullptr, pitch, 1, 300, 2));
  LAST("set2d null pointer width 0", cudaMemset2D(nullptr, pitch, 1, 0, 2));
  cudaFree(d);
}

static void set3d_part() {
  cudaPitchedPtr pp{}; const cudaExtent ext = make_cudaExtent(100, 3, 2);
  cudaMalloc3D(&pp, ext);
  printf("set3d buffer pitch %zu xsize %zu ysize %zu\n", pp.pitch, pp.xsize, pp.ysize);
  const size_t total = pp.pitch * 3 * 2;
  unsigned char* hb = (unsigned char*)calloc(total, 1);
  struct Case { const char* name; size_t w, h, dd; size_t pitch; int value; };
  const Case cases[] = {
    {"full", 100, 3, 2, 0, 0x21}, {"width 0", 0, 3, 2, 0, 0x22}, {"height 0", 100, 0, 2, 0, 0x22}, {"depth 0", 100, 3, 0, 0, 0x22},
    {"part", 40, 2, 1, 0, 0x23}, {"pitch below width", 100, 3, 2, 99, 0x24}, {"width above pitch", pp.pitch + 1, 1, 1, 0, 0x25},
    {"value 0x3ff", 100, 1, 1, 0, 0x3ff}, {"pitch 0", 100, 1, 1, 1, 0x26},
  };
  for (const Case& c : cases) {
    cudaMemset(pp.ptr, 0, total); cudaDeviceSynchronize(); cudaGetLastError();
    cudaPitchedPtr q = pp; if (c.pitch) q.pitch = c.pitch == 1 ? 0 : c.pitch;
    const int e = cudaMemset3D(q, c.value, make_cudaExtent(c.w + (wrong && c.w == 40), c.h, c.dd));
    const int l = cudaGetLastError(); const int s = cudaDeviceSynchronize(); cudaGetLastError();
    memset(hb, 0, total); cudaMemcpy(hb, pp.ptr, total, cudaMemcpyDeviceToHost); cudaGetLastError();
    printf("set3d %s: error %d, last %d, sync %d, bytes %08x\n", c.name, e, l, s, digest(hb, total));
  }
  cudaPitchedPtr np = pp; np.ptr = nullptr;
  LAST("set3d null pointer", cudaMemset3D(np, 1, ext));
  LAST("set3d null pointer empty", cudaMemset3D(np, 1, make_cudaExtent(0, 3, 2)));
  free(hb); cudaFree(pp.ptr);
}

static void copy3d_part() {
  cudaPitchedPtr dp{}; const cudaExtent ext = make_cudaExtent(64, 4, 3);
  cudaMalloc3D(&dp, ext);
  const size_t total = dp.pitch * 4 * 3;
  static unsigned char src[96 * 5 * 4]; pattern(src, sizeof src, 5);
  unsigned char* hb = (unsigned char*)calloc(total, 1);
  struct Case { const char* name; size_t w, h, dd; size_t sx, sy, sz, dx, dy, dz; size_t spitch; int kind; int null_src; };
  const Case cases[] = {
    {"h2d full", 64, 4, 3, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyHostToDevice, 0},
    {"h2d positions", 30, 2, 2, 3, 1, 1, 5, 1, 1, 96, cudaMemcpyHostToDevice, 0},
    {"h2d width 0", 0, 4, 3, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyHostToDevice, 0},
    {"h2d depth 0", 64, 4, 0, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyHostToDevice, 0},
    {"h2d source pitch below width", 64, 4, 3, 0, 0, 0, 0, 0, 0, 63, cudaMemcpyHostToDevice, 0},
    {"h2d past destination pitch", 64, 1, 1, 0, 0, 0, dp.pitch - 10, 0, 0, 96, cudaMemcpyHostToDevice, 0},
    {"kind 9", 64, 4, 3, 0, 0, 0, 0, 0, 0, 96, 9, 0},
    {"default kind", 64, 4, 3, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyDefault, 0},
    {"no source", 64, 4, 3, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyHostToDevice, 1},
    {"no source width 0", 0, 4, 3, 0, 0, 0, 0, 0, 0, 96, cudaMemcpyHostToDevice, 1},
  };
  for (const Case& c : cases) {
    cudaMemset(dp.ptr, 0x99, total); cudaDeviceSynchronize(); cudaGetLastError();
    cudaMemcpy3DParms p{};
    p.srcPtr = make_cudaPitchedPtr(c.null_src ? nullptr : src, c.spitch, 96, 5);
    p.srcPos = make_cudaPos(c.sx, c.sy, c.sz);
    p.dstPtr = dp; p.dstPos = make_cudaPos(c.dx + (wrong && c.dx == 5), c.dy, c.dz);
    p.extent = make_cudaExtent(c.w, c.h, c.dd); p.kind = cudaMemcpyKind(c.kind);
    const int e = cudaMemcpy3D(&p); const int l = cudaGetLastError();
    memset(hb, 0, total); cudaMemcpy(hb, dp.ptr, total, cudaMemcpyDeviceToHost); cudaGetLastError();
    printf("copy3d %s: error %d, last %d, bytes %08x\n", c.name, e, l, digest(hb, total));
  }
  LAST("copy3d null parameters", cudaMemcpy3D(nullptr));
  cudaMemcpy3DParms nod{}; nod.srcPtr = make_cudaPitchedPtr(src, 96, 96, 5); nod.extent = make_cudaExtent(8, 1, 1); nod.kind = cudaMemcpyHostToDevice;
  LAST("copy3d no destination", cudaMemcpy3D(&nod));
  free(hb); cudaFree(dp.ptr);
}

static void info_part() {
  void* held = nullptr;
  if (wrong) cudaMalloc(&held, size_t(1) << 20);  // then free is below total
  size_t f = 1, t = 1;
  LAST("info both", cudaMemGetInfo(&f, &t));
  printf("info total %zu, free within total %d, free nonzero %d\n", t, f <= t, f > 0);
  size_t t2 = 1;
  LAST("info null free", wrong ? cudaMemGetInfo(&t2, nullptr) : cudaMemGetInfo(nullptr, &t2));
  printf("info null free total %zu\n", t2);
  size_t f2 = 0;
  LAST("info null total", cudaMemGetInfo(&f2, nullptr));
  printf("info null total free nonzero %d\n", f2 > 0);
  LAST("info both null", cudaMemGetInfo(nullptr, nullptr));
  if (held) cudaFree(held);
}

static void attributes(const char* name, const void* p, const void* base) {
  cudaPointerAttributes a; memset(&a, 0x7b, sizeof a);
  const int e = cudaPointerGetAttributes(&a, p); const int l = cudaGetLastError();
  char dp[32], hp[32]; rel(dp, sizeof dp, a.devicePointer, base); rel(hp, sizeof hp, a.hostPointer, base);
  if (e) printf("attributes %s: error %d, last %d\n", name, e, l);
  else printf("attributes %s: error %d, last %d, type %d, device %d, device pointer %s, host pointer %s\n", name, e, l, int(a.type), a.device, dp, hp);
}

static void attributes_part() {
  void* dev = nullptr; cudaMalloc(&dev, 4096);
  void* man = nullptr; cudaMallocManaged(&man, 4096);
  void* pin = nullptr; cudaMallocHost(&pin, 4096);
  void* mapped = nullptr; cudaHostAlloc(&mapped, 4096, cudaHostAllocMapped);
  void* wc = nullptr; cudaHostAlloc(&wc, 4096, cudaHostAllocWriteCombined | cudaHostAllocPortable);
  void* pitched = nullptr; size_t pitch = 0; cudaMallocPitch(&pitched, &pitch, 100, 2);
  char* heap = (char*)malloc(8192); void* reg = heap + 4096 - ((uintptr_t)heap % 4096);
  cudaHostRegister(reg, 4096, cudaHostRegisterDefault); cudaGetLastError();
  int on_stack = 0;
  attributes("device", dev, dev);
  attributes("device interior", (char*)dev + 100 + (wrong ? 1 : 0), dev);
  attributes("device last byte", (char*)dev + 4095, dev);
  attributes("pitched", pitched, pitched);
  attributes("managed", man, man);
  attributes("managed interior", (char*)man + 2000, man);
  attributes("malloc host", pin, pin);
  attributes("malloc host interior", (char*)pin + 4000, pin);
  attributes("host alloc mapped", mapped, mapped);
  attributes("host alloc write combined", wc, wc);
  attributes("registered", reg, reg);
  attributes("registered interior", (char*)reg + 10, reg);
  attributes("heap", heap, heap);
  attributes("stack", &on_stack, &on_stack);
  attributes("null", nullptr, nullptr);
  LAST("attributes null output", cudaPointerGetAttributes(nullptr, dev));
  cudaHostUnregister(reg); cudaGetLastError();
  attributes("unregistered again", reg, reg);
  cudaFree(dev);
  attributes("freed device", dev, dev);
  cudaFreeHost(pin);
  attributes("freed malloc host", pin, pin);
  free(heap); cudaFree(man); cudaFreeHost(mapped); cudaFreeHost(wc); cudaFree(pitched);
}

static void host_part() {
  for (unsigned flags : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 15u, 16u, 0x80000000u}) {
    void* p = (void*)1;
    const int e = cudaHostAlloc(&p, 4096, flags ^ (wrong && flags == 6u ? 1u : 0u)); const int l = cudaGetLastError();
    unsigned got = 999; int ge = -1; void* dp = (void*)1; int de = -1;
    if (e == 0) { ge = cudaHostGetFlags(&got, p); de = cudaHostGetDevicePointer(&dp, p, 0); cudaGetLastError(); }
    char dr[32]; rel(dr, sizeof dr, e == 0 ? dp : nullptr, p);
    printf("host alloc flags %u: error %d, last %d, pointer %s, get flags %d value %u, device pointer %d %s\n", flags, e, l, p ? "set" : "null",
           ge, e == 0 ? got : 0u, de, dr);
    if (e == 0) { int fe = cudaFreeHost(p); printf("then free host: error %d\n", fe); }
  }
  for (size_t size : {size_t(0), size_t(1), size_t(1) << 20, SIZE_MAX, size_t(1) << 50}) {
    void* p = (void*)1;
    const int e = cudaMallocHost(&p, size); const int l = cudaGetLastError();
    unsigned got = 999; int ge = -1;
    if (e == 0 && p) { ge = cudaHostGetFlags(&got, p); cudaGetLastError(); }
    printf("malloc host %zu: error %d, last %d, pointer %s, get flags %d value %u\n", size, e, l, p ? "set" : "null", ge, ge == 0 ? got : 0u);
    if (e == 0 && p) cudaFreeHost(p);
    p = (void*)1;
    const int e2 = cudaHostAlloc(&p, size, cudaHostAllocMapped); const int l2 = cudaGetLastError();
    printf("host alloc mapped %zu: error %d, last %d, pointer %s\n", size, e2, l2, p ? "set" : "null");
    if (e2 == 0 && p) cudaFreeHost(p);
  }
  LAST("malloc host null", cudaMallocHost(nullptr, 64));
  LAST("host alloc null", cudaHostAlloc(nullptr, 64, 0));
  LAST("free host null", cudaFreeHost(nullptr));
  int x = 0;
  LAST("free host of a stack pointer", cudaFreeHost(&x));
  void* d = nullptr; cudaMalloc(&d, 64);
  LAST("free host of device memory", cudaFreeHost(d));
  cudaFree(d);
  void* p = nullptr; cudaMallocHost(&p, 64);
  LAST("free of malloc host memory", cudaFree(p));
  LAST("then free host", cudaFreeHost(p));
}

int main(int argc, char** argv) {
  wrong = argc > 1 && !strcmp(argv[1], "--wrong");
  cudaFree(nullptr);
  pitch_part();
  copy2d_part();
  set2d_part();
  set3d_part();
  copy3d_part();
  info_part();
  attributes_part();
  host_part();
  printf("end: last %d\n", int(cudaGetLastError()));
  return 0;
}
