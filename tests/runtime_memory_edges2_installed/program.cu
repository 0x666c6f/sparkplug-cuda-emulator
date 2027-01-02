// SPDX-License-Identifier: Apache-2.0
// Runtime memory edge cases on a GB10, part 2: cudaMallocPitch near the pitch limit, cudaMemcpy2D and cudaMemcpy3D between device,
// managed and pinned memory in every direction, cudaMemcpy3D and cudaMemset3D whose extent passes the height of the pitched pointer,
// cudaMemset2D and cudaMemset3D of managed and pinned memory, and cudaPointerGetAttributes of pool, attach-host managed, cudaMalloc3D
// and static memory. Each call is in its own statement. No address is printed: pointers are shown relative to their allocation.
// nvcc -std=c++17 -arch=sm_121a program.cu; the emulator builds the same file as C++ against its installed package.
// --wrong (emulator controls only): one size, value or offset in each part is changed, so each part must differ.
#include <cuda_runtime.h>
#if !defined(__CUDACC__)
#include <last_error.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

static int wrong = 0;

static unsigned digest(const unsigned char* b, size_t n) {
  unsigned h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 16777619u;
  return h;
}
static void pattern(unsigned char* b, size_t n, unsigned seed) { for (size_t i = 0; i < n; ++i) b[i] = (unsigned char)(i * 13 + seed); }
static void rel(char* out, size_t n, const void* p, const void* base) {
  if (!p) snprintf(out, n, "null");
  else snprintf(out, n, "%+lld", (long long)((const char*)p - (const char*)base));
}

static void pitch_part() {
  const size_t widths[] = {65535, 65536, size_t(1) << 20, (size_t(1) << 31) - 1, size_t(1) << 31, (size_t(1) << 31) + 1, size_t(1) << 32};
  for (size_t w : widths) {
    void* p = (void*)1;
    size_t pitch = 777;
    const size_t width = wrong && w == 65535 ? 65537 : w;
    const int e = int(cudaMallocPitch(&p, &pitch, width, 1));
    const int l = int(cudaGetLastError());
    printf("pitch2 %zu x 1: error %d, last %d, pitch %zu, pointer %s\n", w, e, l, pitch, p ? "set" : "null");
    if (e == 0 && p) cudaFree(p);
  }
}

// Three kinds of memory with the same 4 rows of 256 bytes at a pitch of 512.
enum Kind { kDevice, kManaged, kPinned, kHeap };
static const char* kind_name[] = {"device", "managed", "pinned", "heap"};
static const size_t kPitch = 512, kRows = 4, kBytes = kPitch * kRows;
static void* make(Kind k) {
  void* p = nullptr;
  if (k == kDevice) cudaMalloc(&p, kBytes);
  if (k == kManaged) cudaMallocManaged(&p, kBytes);
  if (k == kPinned) cudaMallocHost(&p, kBytes);
  if (k == kHeap) p = malloc(kBytes);
  return p;
}
static void drop(Kind k, void* p) {
  if (k == kDevice || k == kManaged) cudaFree(p);
  if (k == kPinned) cudaFreeHost(p);
  if (k == kHeap) free(p);
}
static unsigned contents(void* p) {
  static unsigned char host[kBytes];
  memset(host, 0, sizeof host);
  cudaMemcpy(host, p, kBytes, cudaMemcpyDefault);
  cudaGetLastError();
  return digest(host, sizeof host);
}
static void fill(void* p, unsigned seed) {
  static unsigned char host[kBytes];
  pattern(host, sizeof host, seed);
  cudaMemcpy(p, host, kBytes, cudaMemcpyDefault);
  cudaGetLastError();
}

static void copy2d_part() {
  for (int s = kDevice; s <= kHeap; ++s) for (int d = kDevice; d <= kHeap; ++d) {
    void* src = make(Kind(s));
    void* dst = make(Kind(d));
    fill(src, 5);
    fill(dst, 0x40);
    const size_t width = wrong && s == kManaged && d == kPinned ? 201 : 200;
    const int e = int(cudaMemcpy2D((char*)dst + 3, kPitch, (char*)src + 9, kPitch, width, 3, cudaMemcpyDefault));
    const int l = int(cudaGetLastError());
    const int y = int(cudaDeviceSynchronize());
    const unsigned c = contents(dst);
    printf("copy2d2 %s to %s: error %d, last %d, sync %d, bytes %08x\n", kind_name[s], kind_name[d], e, l, y, c);
    drop(Kind(s), src);
    drop(Kind(d), dst);
  }
  // A copy within one buffer whose rows overlap: the GB10 copies row after row.
  void* buf = make(kDevice);
  fill(buf, 7);
  const int e = int(cudaMemcpy2D((char*)buf + 16, kPitch, buf, kPitch, 300, 3, cudaMemcpyDeviceToDevice));
  const int l = int(cudaGetLastError());
  const int y = int(cudaDeviceSynchronize());
  const unsigned c = contents(buf);
  printf("copy2d2 overlapping rows: error %d, last %d, sync %d, bytes %08x\n", e, l, y, c);
  drop(kDevice, buf);
}

static void copy3d_part() {
  struct Case { const char* name; int src, dst; size_t w, h, d, ysize; int kind; };
  const Case cases[] = {
    {"device to device", kDevice, kDevice, 100, 2, 2, 2, cudaMemcpyDeviceToDevice},
    {"device to pinned", kDevice, kPinned, 100, 2, 2, 2, cudaMemcpyDeviceToHost},
    {"managed to device", kManaged, kDevice, 100, 2, 2, 2, cudaMemcpyDefault},
    {"pinned to managed", kPinned, kManaged, 100, 2, 2, 2, cudaMemcpyDefault},
    {"height past ysize", kDevice, kDevice, 100, 3, 1, 2, cudaMemcpyDeviceToDevice},
    {"depth with ysize 1", kDevice, kDevice, 100, 1, 2, 1, cudaMemcpyDeviceToDevice},
    {"ysize 0", kDevice, kDevice, 100, 1, 2, 0, cudaMemcpyDeviceToDevice},
  };
  for (const Case& c : cases) {
    void* src = make(Kind(c.src));
    void* dst = make(Kind(c.dst));
    fill(src, 11);
    fill(dst, 0x22);
    cudaMemcpy3DParms p{};
    const size_t ysize = wrong && c.ysize == 1 ? 2 : c.ysize;
    p.srcPtr = make_cudaPitchedPtr(src, kPitch, 256, ysize);
    p.dstPtr = make_cudaPitchedPtr(dst, kPitch, 256, ysize);
    p.extent = make_cudaExtent(c.w, c.h, c.d);
    p.kind = cudaMemcpyKind(c.kind);
    const int e = int(cudaMemcpy3D(&p));
    const int l = int(cudaGetLastError());
    const int y = int(cudaDeviceSynchronize());
    const unsigned d = contents(dst);
    printf("copy3d2 %s: error %d, last %d, sync %d, bytes %08x\n", c.name, e, l, y, d);
    drop(Kind(c.src), src);
    drop(Kind(c.dst), dst);
  }
}

static void set_part() {
  for (int k = kDevice; k <= kHeap; ++k) {
    void* p = make(Kind(k));
    fill(p, 3);
    const int value = wrong && k == kPinned ? 0x5b : 0x5a;
    const int e = int(cudaMemset2D((char*)p + 1, kPitch, value, 250, 3));
    const int l = int(cudaGetLastError());
    const int y = int(cudaDeviceSynchronize());
    const unsigned c = contents(p);
    printf("set2 2d %s: error %d, last %d, sync %d, bytes %08x\n", kind_name[k], e, l, y, c);
    fill(p, 4);
    const int e3 = int(cudaMemset3D(make_cudaPitchedPtr(p, kPitch, 256, 2), 0x6b, make_cudaExtent(120, 2, 2)));
    const int l3 = int(cudaGetLastError());
    const int y3 = int(cudaDeviceSynchronize());
    const unsigned c3 = contents(p);
    printf("set2 3d %s: error %d, last %d, sync %d, bytes %08x\n", kind_name[k], e3, l3, y3, c3);
    drop(Kind(k), p);
  }
  void* p = make(kDevice);
  for (size_t ysize : {size_t(1), size_t(0), size_t(3)}) {
    fill(p, 6);
    const int e = int(cudaMemset3D(make_cudaPitchedPtr(p, kPitch, 256, ysize), 0x71, make_cudaExtent(64, 2, 2)));
    const int l = int(cudaGetLastError());
    const int y = int(cudaDeviceSynchronize());
    const unsigned c = contents(p);
    printf("set2 3d ysize %zu: error %d, last %d, sync %d, bytes %08x\n", ysize, e, l, y, c);
  }
  drop(kDevice, p);
}

static int static_bytes[64];

static void attributes(const char* name, const void* p, const void* base) {
  cudaPointerAttributes a;
  memset(&a, 0x7b, sizeof a);
  const int e = int(cudaPointerGetAttributes(&a, p));
  const int l = int(cudaGetLastError());
  char dp[32], hp[32];
  rel(dp, sizeof dp, a.devicePointer, base);
  rel(hp, sizeof hp, a.hostPointer, base);
  if (e) printf("attributes2 %s: error %d, last %d\n", name, e, l);
  else printf("attributes2 %s: error %d, last %d, type %d, device %d, device pointer %s, host pointer %s\n", name, e, l, int(a.type), a.device, dp, hp);
}

static void attributes_part() {
  void* pool = nullptr;
  cudaMallocAsync(&pool, 4096, nullptr);
  cudaStreamSynchronize(nullptr);
  void* attached = nullptr;
  cudaMallocManaged(&attached, 4096, cudaMemAttachHost);
  cudaPitchedPtr volume{};
  cudaMalloc3D(&volume, make_cudaExtent(100, 3, 2));
  void* dev = nullptr;
  cudaMalloc(&dev, 4096);
  attributes("pool", pool, pool);
  attributes("pool interior", (char*)pool + (wrong ? 101 : 100), pool);
  attributes("managed attached to the host", attached, attached);
  attributes("malloc3d", volume.ptr, volume.ptr);
  attributes("malloc3d last row padding", (char*)volume.ptr + volume.pitch * 6 - 1, volume.ptr);
  attributes("device one past the end", (char*)dev + 4096, dev);
  attributes("static", static_bytes, static_bytes);
  cudaFreeAsync(pool, nullptr);
  cudaStreamSynchronize(nullptr);
  attributes("pool after free", pool, pool);
  cudaFree(attached);
  cudaFree(volume.ptr);
  cudaFree(dev);
}

int main(int argc, char** argv) {
  wrong = argc > 1 && !strcmp(argv[1], "--wrong");
  cudaFree(nullptr);
  pitch_part();
  copy2d_part();
  copy3d_part();
  set_part();
  attributes_part();
  const int l = int(cudaGetLastError());
  printf("end: last %d\n", l);
  return 0;
}
