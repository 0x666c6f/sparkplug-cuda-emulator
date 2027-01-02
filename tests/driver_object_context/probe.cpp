// Driver calls that name a stream, event, pool or pointer, made with no current context.
#include <cuda.h>
#include <cstdio>
#include <cstring>
#define T(x) printf("%-58s %d\n", #x, int(x))

static unsigned fnv(const unsigned char* p, size_t n) {
  unsigned h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 16777619u;
  return h;
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  cuInit(0);
  CUdevice d;
  cuDeviceGet(&d, 0);
  CUcontext c, k;
  cuDevicePrimaryCtxRetain(&c, d);
  cuCtxPushCurrent(c);
  CUstream s;
  cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, -1);
  CUevent e, f, g;
  cuEventCreate(&e, 0);
  cuEventCreate(&f, 0);
  cuEventCreate(&g, CU_EVENT_DISABLE_TIMING);
  CUdeviceptr p;
  cuMemAlloc(&p, 4096);
  void* h;
  cuMemAllocHost(&h, 4096);
  CUmemoryPool pool;
  cuDeviceGetDefaultMemPool(&pool, d);
  cuCtxPopCurrent(&k);

  CUcontext cur = reinterpret_cast<CUcontext>(1);
  T(cuCtxGetCurrent(&cur));
  printf("current %d\n", cur != nullptr);

  // Queries of a created stream.
  int v = 7;
  unsigned u = 7;
  unsigned long long id = 0;
  CUcontext sc = nullptr;
  CUdevice sd = -1;
  T(cuStreamGetPriority(s, &v));
  printf("priority %d\n", v);
  T(cuStreamGetFlags(s, &u));
  printf("flags %u\n", u);
  T(cuStreamGetId(s, &id));
  T(cuStreamGetCtx(s, &sc));
  printf("stream_ctx_is_primary %d\n", sc == c);
  T(cuStreamGetDevice(s, &sd));
  printf("stream_device %d\n", sd);
  T(cuStreamGetPriority(s, nullptr));
  T(cuStreamGetFlags(s, nullptr));

  // Data moved on the created stream.
  unsigned char b[256], r[256];
  for (int i = 0; i < 256; ++i) b[i] = static_cast<unsigned char>(i * 7 + 3);
  memset(r, 0, sizeof r);
  T(cuMemcpyHtoDAsync(p, b, 256, s));
  T(cuMemcpyDtoDAsync(p + 1024, p, 256, s));
  T(cuMemsetD8Async(p + 1024 + 64, 0xA5, 16, s));
  T(cuMemsetD32Async(p + 1024 + 128, 0x01020304u, 4, s));
  T(cuMemcpyAsync(p + 2048, p + 1024, 256, s));
  T(cuMemcpyDtoHAsync(r, p + 2048, 256, s));
  T(cuStreamSynchronize(s));
  printf("bytes %02x %02x %02x %02x fnv %08x\n", r[0], r[64], r[128], r[255], fnv(r, 256));

  // Events on the created stream.
  float ms = -1;
  T(cuEventRecord(e, s));
  T(cuEventSynchronize(e));
  T(cuEventQuery(e));
  T(cuEventRecord(f, s));
  T(cuEventSynchronize(f));
  T(cuEventElapsedTime(&ms, e, f));
  printf("elapsed_nonnegative %d\n", ms >= 0);
  T(cuEventRecordWithFlags(g, s, CU_EVENT_RECORD_DEFAULT));
  T(cuEventElapsedTime(&ms, e, g));
  T(cuStreamWaitEvent(s, e, 0));

  // Stream-ordered allocation on the created stream.
  CUdeviceptr q = 0, q2 = 0;
  T(cuMemAllocFromPoolAsync(&q, 256, pool, s));
  T(cuMemAllocAsync(&q2, 256, s));
  T(cuMemsetD8Async(q, 0x3C, 256, s));
  T(cuMemcpyDtoHAsync(r, q, 4, s));
  T(cuMemFreeAsync(q, s));
  T(cuMemFreeAsync(q2, s));
  T(cuStreamSynchronize(s));
  printf("pool_bytes %02x %02x\n", r[0], r[3]);

  // Built-in streams with no current context.
  T(cuStreamQuery(nullptr));
  T(cuStreamQuery(CU_STREAM_LEGACY));
  T(cuStreamQuery(CU_STREAM_PER_THREAD));
  T(cuStreamSynchronize(nullptr));
  T(cuStreamGetPriority(nullptr, &v));
  T(cuStreamGetFlags(nullptr, &u));
  T(cuStreamGetCtx(nullptr, &sc));
  T(cuEventRecord(g, nullptr));
  T(cuStreamWaitEvent(nullptr, e, 0));
  T(cuMemcpyHtoDAsync(p, b, 8, nullptr));
  T(cuMemsetD8Async(p, 1, 8, nullptr));
  T(cuMemAllocAsync(&q, 64, nullptr));
  T(cuLaunchHostFunc(nullptr, [](void*) {}, nullptr));

  // Bad pointers with no current context.
  T(cuMemFree(0));
  T(cuMemFree(0x1234));
  T(cuMemFreeHost(nullptr));
  T(cuMemFreeHost(b));
  T(cuPointerGetAttribute(&v, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, 0x1234));
  // An unmapped address in cuMemcpyHtoDAsync with no current context ends the process
  // inside the driver on a GB10 (gpuq job 2274), so it has no return code to compare.

  // Pointer attributes with no current context.
  CUcontext pc = nullptr;
  int ordinal = -1;
  unsigned mt = 0;
  T(cuPointerGetAttribute(&pc, CU_POINTER_ATTRIBUTE_CONTEXT, p));
  printf("pointer_ctx_is_primary %d\n", pc == c);
  T(cuPointerGetAttribute(&mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p));
  printf("pointer_memory_type %u\n", mt);
  T(cuPointerGetAttribute(&ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, p));
  printf("pointer_ordinal %d\n", ordinal);
  T(cuPointerGetAttribute(&mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, reinterpret_cast<CUdeviceptr>(h)));
  printf("host_memory_type %u\n", mt);

  // Another context current: the stream and pointers keep their own.
  CUcontext other = nullptr;
  T(cuCtxCreate(&other, nullptr, 0, d));
  T(cuStreamQuery(s));
  T(cuStreamGetCtx(s, &sc));
  printf("other_stream_ctx_is_primary %d\n", sc == c);
  T(cuMemcpyHtoDAsync(p, b, 16, s));
  T(cuEventRecord(e, s));
  T(cuStreamSynchronize(s));
  T(cuPointerGetAttribute(&pc, CU_POINTER_ATTRIBUTE_CONTEXT, p));
  printf("other_pointer_ctx_is_primary %d\n", pc == c);
  T(cuCtxDestroy(other));
  T(cuCtxGetCurrent(&cur));
  printf("current_after_destroy %d\n", cur != nullptr);

  // Release without a current context.
  T(cuEventDestroy(g));
  T(cuEventDestroy(f));
  T(cuEventDestroy(e));
  T(cuMemFreeHost(h));
  T(cuMemFree(p));
  T(cuStreamDestroy(s));

  // Still refused: calls that make an object or use the current context.
  T(cuMemAlloc(&q, 8));
  T(cuStreamCreate(&s, 0));
  T(cuEventCreate(&e, 0));
  T(cuCtxSynchronize());
  T(cuMemcpyHtoD(q, b, 8));
  cuDevicePrimaryCtxRelease(d);
  return 0;
}
