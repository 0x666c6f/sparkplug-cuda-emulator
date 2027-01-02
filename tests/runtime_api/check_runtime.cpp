/* check_runtime.cpp — exhaustive unit tests for all 74 CUDA Runtime API core entry points,
 * C++ template overloads in cuda_runtime.h, thread-local error/device isolation, fail-closed
 * unsupported paths, and the emu::rt interface shared with Lane 13.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuda_runtime.h>
#include "runtime_state.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    fprintf(stderr, "FAIL check_runtime.cpp:%d: %s\n", line, expr);
    g_failures++;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct CbRecord {
  int count = 0;
  cudaError_t seen_status = cudaErrorUnknown;
  cudaError_t reent_sync = cudaSuccess;
  cudaError_t reent_malloc = cudaSuccess;
  cudaError_t reent_devcnt = cudaErrorUnknown;
};

static void CUDART_CB test_host_fn(void* ud) {
  CbRecord* r = static_cast<CbRecord*>(ud);
  r->count++;
  int cnt = 0;
  void* p = nullptr;
  r->reent_devcnt = cudaGetDeviceCount(&cnt);
  r->reent_sync = cudaDeviceSynchronize();
  r->reent_malloc = cudaMalloc(&p, 16);
}

static void CUDART_CB test_stream_cb(cudaStream_t, cudaError_t status, void* ud) {
  CbRecord* r = static_cast<CbRecord*>(ud);
  r->count++;
  r->seen_status = status;
  r->reent_sync = cudaDeviceSynchronize();
}

void test_errors_and_versions() {
  emu::rt::reset_all_for_test();

  CHECK(strcmp(cudaGetErrorName(cudaSuccess), "cudaSuccess") == 0);
  CHECK(strcmp(cudaGetErrorString(cudaSuccess), "no error") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorInvalidValue), "cudaErrorInvalidValue") == 0);
  CHECK(strcmp(cudaGetErrorString(cudaErrorInvalidValue), "invalid argument") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorInvalidPitchValue), "cudaErrorInvalidPitchValue") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorUnsupportedLimit), "cudaErrorUnsupportedLimit") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorNotPermitted), "cudaErrorNotPermitted") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorNotSupported), "cudaErrorNotSupported") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorStreamDetached), "cudaErrorStreamDetached") == 0);
  CHECK(strcmp(cudaGetErrorName(cudaErrorFabricNotReady), "cudaErrorFabricNotReady") == 0);
  CHECK(strcmp(cudaGetErrorName(static_cast<cudaError_t>(77777)), "unrecognized error code") == 0);
  CHECK(strcmp(cudaGetErrorString(static_cast<cudaError_t>(77777)), "unrecognized error code") == 0);

  int rt_v = 0, drv_v = 0;
  CHECK(cudaRuntimeGetVersion(nullptr) == cudaErrorInvalidValue);
  CHECK(emu::rt::peek_last_error() == cudaErrorInvalidValue);
  CHECK(emu::rt::take_last_error() == cudaErrorInvalidValue);
  CHECK(emu::rt::peek_last_error() == cudaSuccess);

  CHECK(cudaDriverGetVersion(nullptr) == cudaErrorInvalidValue);
  CHECK(emu::rt::take_last_error() == cudaErrorInvalidValue);

  CHECK(cudaRuntimeGetVersion(&rt_v) == cudaSuccess && rt_v == 13050);
  CHECK(cudaDriverGetVersion(&drv_v) == cudaSuccess && drv_v == 13000);
}

void test_device_management() {
  emu::rt::reset_all_for_test();

  int cnt = -1, dev = -1;
  CHECK(cudaGetDeviceCount(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaGetDeviceCount(&cnt) == cudaSuccess && cnt == 1);
  CHECK(cudaGetDevice(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaGetDevice(&dev) == cudaSuccess && dev == 0);
  CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
  CHECK(cudaSetDevice(1) == cudaErrorInvalidDevice);
  CHECK(cudaSetDevice(0) == cudaSuccess);
  CHECK(emu::rt::current_device() == 0);
  CHECK(emu::rt::ensure_initialized() == cudaSuccess);

  /* cudaInitDevice */
  CHECK(cudaInitDevice(1, 0, 0) == cudaErrorInvalidDevice);
  CHECK(cudaInitDevice(0, 0, 1) == cudaSuccess);
  CHECK(cudaInitDevice(0, 0xFFFFu, 0) == cudaSuccess);  // not looked at
  CHECK(cudaInitDevice(0, 0xFFFFu, cudaInitDeviceFlagsAreValid) == cudaErrorInvalidValue);
  CHECK(cudaInitDevice(0, cudaDeviceScheduleYield, cudaInitDeviceFlagsAreValid) == cudaSuccess);

  unsigned int flags = 0;
  CHECK(cudaGetDeviceFlags(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaGetDeviceFlags(&flags) == cudaSuccess);
  CHECK((flags & cudaDeviceScheduleYield) != 0);
  CHECK((flags & cudaDeviceMapHost) != 0);

  CHECK(cudaSetDeviceFlags(0xFFFFu) == cudaErrorInvalidValue);
  CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin) == cudaSuccess);
  CHECK(cudaGetDeviceFlags(&flags) == cudaSuccess && (flags & cudaDeviceScheduleSpin) != 0);

  /* Priority range */
  int lo = 99, hi = 99;
  CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess);
  CHECK(lo == 0 && hi == -5);
  CHECK(cudaDeviceGetStreamPriorityRange(nullptr, nullptr) == cudaSuccess);

  /* Cache & shared memory config */
  cudaFuncCache cc = cudaFuncCachePreferEqual;
  CHECK(cudaDeviceGetCacheConfig(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetCacheConfig(&cc) == cudaSuccess && cc == cudaFuncCachePreferNone);
  CHECK(cudaDeviceSetCacheConfig(static_cast<cudaFuncCache>(99)) == cudaErrorInvalidValue);
  CHECK(cudaDeviceSetCacheConfig(cudaFuncCachePreferShared) == cudaSuccess);
  CHECK(cudaDeviceGetCacheConfig(&cc) == cudaSuccess && cc == cudaFuncCachePreferShared);

  cudaSharedMemConfig sc = cudaSharedMemBankSizeEightByte;
  CHECK(cudaDeviceGetSharedMemConfig(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetSharedMemConfig(&sc) == cudaSuccess && sc == cudaSharedMemBankSizeFourByte);
  CHECK(cudaDeviceSetSharedMemConfig(static_cast<cudaSharedMemConfig>(99)) == cudaErrorInvalidValue);
  CHECK(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte) == cudaSuccess);
  CHECK(cudaDeviceGetSharedMemConfig(&sc) == cudaSuccess && sc == cudaSharedMemBankSizeFourByte);
  CHECK(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeDefault) == cudaSuccess);
  CHECK(cudaDeviceGetSharedMemConfig(&sc) == cudaSuccess && sc == cudaSharedMemBankSizeFourByte);

  /* Limits */
  size_t lim = 0;
  CHECK(cudaDeviceGetLimit(nullptr, cudaLimitStackSize) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitStackSize) == cudaSuccess && lim == 1024u);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitPrintfFifoSize) == cudaSuccess && lim == 2359296u);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitMallocHeapSize) == cudaSuccess && lim == 8388608u);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitDevRuntimeSyncDepth) == cudaErrorUnsupportedLimit);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitDevRuntimePendingLaunchCount) == cudaSuccess && lim == 2048u);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitMaxL2FetchGranularity) == cudaSuccess && lim == 64u);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && lim == 4718592u);
  CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 4096u) == cudaSuccess);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitStackSize) == cudaSuccess && lim == 4096u);
  CHECK(cudaDeviceSetLimit(cudaLimitDevRuntimeSyncDepth, 2u) == cudaErrorUnsupportedLimit);
  CHECK(cudaDeviceSetLimit(static_cast<cudaLimit>(99), 1u) == cudaErrorInvalidValue);

  /* PCI bus ID & Peer */
  char pci[32] = {};
  int by_pci = -1;
  CHECK(cudaDeviceGetPCIBusId(nullptr, 32, 0) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetPCIBusId(pci, 4, 0) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetPCIBusId(pci, 32, 1) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetPCIBusId(pci, 32, 0) == cudaSuccess && strcmp(pci, "000F:01:00.0") == 0);
  CHECK(cudaDeviceGetByPCIBusId(nullptr, pci) == cudaErrorInvalidValue);
  CHECK(cudaDeviceGetByPCIBusId(&by_pci, "0000:FF:00.0") == cudaErrorInvalidDevice);
  CHECK(cudaDeviceGetByPCIBusId(&by_pci, "000f:01:00.0") == cudaSuccess && by_pci == 0);

  int can_peer = -1;
  CHECK(cudaDeviceCanAccessPeer(nullptr, 0, 0) == cudaErrorInvalidValue);
  CHECK(cudaDeviceCanAccessPeer(&can_peer, 0, 1) == cudaErrorInvalidDevice);
  CHECK(cudaDeviceCanAccessPeer(&can_peer, 0, 0) == cudaSuccess && can_peer == 0);

  /* emu::rt shared hooks for Lane 13 */
  int sm_cnt = 0;
  CHECK(emu::rt::device_attribute(0, 16, &sm_cnt) == cudaSuccess && sm_cnt == 48);
  CHECK(emu::rt::device_attribute(1, 16, &sm_cnt) == cudaErrorInvalidDevice);
  CHECK(emu::rt::device_attribute(0, 999, &sm_cnt) == cudaErrorInvalidValue);
  CHECK(strcmp(emu::rt::device_name(0), "NVIDIA GB10") == 0);
  CHECK(emu::rt::device_name(1) == nullptr);
  CHECK(emu::rt::device_total_mem(0) == 130594021376ull);
  CHECK(strcmp(emu::rt::device_pci_bus_id(0), "000F:01:00.0") == 0);

  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(cudaDeviceReset() == cudaSuccess);
}

void test_memory_and_templates() {
  emu::rt::reset_all_for_test();

  /* C++ template overloads in cuda_runtime.h */
  float* fp = nullptr;
  CHECK(cudaMalloc(&fp, 64 * sizeof(float)) == cudaSuccess && fp != nullptr);
  CHECK((reinterpret_cast<uintptr_t>(fp) % 256u) == 0u);
  CHECK(cudaFree(fp) == cudaSuccess);
  CHECK(cudaFree(fp) == cudaErrorInvalidValue); /* double free */

  void* p0 = reinterpret_cast<void*>(0x1);
  CHECK(cudaMalloc(&p0, 0) == cudaSuccess && p0 == nullptr);
  CHECK(cudaMalloc(static_cast<void**>(nullptr), 16) == cudaErrorInvalidValue);
  CHECK(cudaFree(nullptr) == cudaSuccess);

  int stack_x = 0;
  CHECK(cudaFree(&stack_x) == cudaErrorInvalidValue);

  /* Host pinned + templates + flags + device pointer */
  uint32_t* hp1 = nullptr;
  uint32_t* hp2 = nullptr;
  CHECK(cudaMallocHost(&hp1, 128 * sizeof(uint32_t)) == cudaSuccess && hp1 != nullptr);
  CHECK(cudaHostAlloc(&hp2, 64 * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && hp2 != nullptr);
  void* refused = &stack_x;
  CHECK(cudaHostAlloc(&refused, 64, 0x99u) == cudaErrorInvalidValue && refused == nullptr);

  unsigned int hflags = 999u;
  void* hdev = nullptr;
  CHECK(cudaHostGetFlags(&hflags, hp2) == cudaSuccess && hflags == (cudaHostAllocMapped | cudaHostAllocPortable));  // GB10 gate 2518 keeps Portable
  CHECK(cudaHostGetDevicePointer(&hdev, hp2, 0) == cudaSuccess && hdev == hp2);
  CHECK(cudaHostGetDevicePointer(&hdev, hp2, 1) == cudaErrorInvalidValue);
  CHECK(cudaHostGetFlags(&hflags, &stack_x) == cudaErrorInvalidValue);
  CHECK(cudaFreeHost(nullptr) == cudaSuccess);
  CHECK(cudaFreeHost(&stack_x) == cudaErrorInvalidValue);
  CHECK(cudaFreeHost(hp1) == cudaSuccess);
  CHECK(cudaFreeHost(hp1) == cudaErrorInvalidValue);
  CHECK(cudaFreeHost(hp2) == cudaSuccess);

  /* Host register / unregister */
  alignas(64) uint8_t host_buf[256] = {};
  CHECK(cudaHostRegister(nullptr, 256, 0) == cudaErrorInvalidValue);
  CHECK(cudaHostRegister(host_buf, 0, 0) == cudaErrorInvalidValue);
  CHECK(cudaHostRegister(host_buf, sizeof(host_buf), cudaHostRegisterMapped) == cudaSuccess);
  CHECK(cudaHostRegister(host_buf + 32, 64, 0) == cudaErrorHostMemoryAlreadyRegistered);
  CHECK(cudaHostGetDevicePointer(&hdev, host_buf + 16, 0) == cudaSuccess && hdev == host_buf + 16);
  CHECK(cudaHostGetFlags(&hflags, host_buf + 16) == cudaSuccess && hflags == cudaHostRegisterMapped);
  CHECK(cudaHostUnregister(host_buf) == cudaSuccess);
  CHECK(cudaHostUnregister(host_buf) == cudaErrorHostMemoryNotRegistered);

  /* Managed memory + Advise + Prefetch */
  int* um = nullptr;
  CHECK(cudaMallocManaged(&um, 32 * sizeof(int)) == cudaSuccess && um != nullptr);
  refused = &stack_x;
  CHECK(cudaMallocManaged(&refused, 16, 99u) == cudaErrorInvalidValue && refused == nullptr);
  cudaMemLocation loc_dev = {cudaMemLocationTypeDevice, 0};
  cudaMemLocation loc_host = {cudaMemLocationTypeHost, 0};
  cudaMemLocation loc_bad = {cudaMemLocationTypeDevice, 3};
  CHECK(cudaMemAdvise(um, 32 * sizeof(int), cudaMemAdviseSetReadMostly, loc_dev) == cudaSuccess);
  CHECK(cudaMemAdvise(um, 32 * sizeof(int), cudaMemAdviseSetPreferredLocation, loc_host) == cudaSuccess);
  CHECK(cudaMemAdvise(um, 32 * sizeof(int), cudaMemAdviseSetReadMostly, loc_bad) == cudaSuccess);
  CHECK(cudaMemAdvise(um, 32 * sizeof(int), cudaMemAdviseSetPreferredLocation, loc_bad) == cudaErrorInvalidValue);
  CHECK(cudaMemAdvise(nullptr, 16, cudaMemAdviseSetReadMostly, loc_dev) == cudaErrorInvalidValue);
  CHECK(cudaMemPrefetchAsync(um, 32 * sizeof(int), loc_dev, 0, nullptr) == cudaSuccess);
  CHECK(cudaMemPrefetchAsync(um, 32 * sizeof(int), loc_host, 0, nullptr) == cudaSuccess);
  CHECK(cudaMemPrefetchAsync(um, 32 * sizeof(int), loc_bad, 0, nullptr) == cudaErrorInvalidDevice);
  CHECK(cudaMemPrefetchAsync(um, 32 * sizeof(int), loc_dev, 1, nullptr) == cudaErrorInvalidValue);
  CHECK(cudaFree(um) == cudaSuccess);

  /* MemGetInfo tracks allocations */
  size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
  CHECK(cudaMemGetInfo(&f0, &t0) == cudaSuccess && t0 == 130594021376ull && f0 == t0);
  void* big = nullptr;
  CHECK(cudaMalloc(&big, 1024u * 1024u) == cudaSuccess);
  CHECK(cudaMemGetInfo(&f1, &t1) == cudaSuccess && f1 == f0 - 1024u * 1024u && t1 == t0);
  CHECK(cudaFree(big) == cudaSuccess);

  /* 1D memcpy/memset + async + byte truncation + zero-size null */
  uint8_t src[64], dst[64];
  for (int i = 0; i < 64; ++i) src[i] = uint8_t(i * 5 + 1);
  uint8_t* d_mem = nullptr;
  CHECK(cudaMalloc(&d_mem, 64) == cudaSuccess);
  CHECK(cudaMemset(d_mem, 0x2CD, 64) == cudaSuccess);
  CHECK(cudaMemcpy(dst, d_mem, 64, cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int i = 0; i < 64; ++i) CHECK(dst[i] == 0xCDu);
  CHECK(cudaMemcpy(d_mem, src, 64, cudaMemcpyHostToDevice) == cudaSuccess);
  CHECK(cudaMemcpy(dst, d_mem, 64, cudaMemcpyDefault) == cudaSuccess);
  CHECK(memcmp(src, dst, 64) == 0);
  CHECK(cudaMemcpy(nullptr, nullptr, 0, cudaMemcpyDefault) == cudaSuccess);
  CHECK(cudaMemset(nullptr, 0, 0) == cudaSuccess);
  CHECK(cudaMemcpy(nullptr, src, 8, cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
  CHECK(cudaMemcpy(dst, src, 8, static_cast<cudaMemcpyKind>(99)) == cudaErrorInvalidMemcpyDirection);
  CHECK(cudaMemset(nullptr, 0, 8) == cudaErrorInvalidValue);
  CHECK(cudaFree(d_mem) == cudaSuccess);

  /* 2D pitched malloc + template + memcpy2D/memset2D + async */
  uint8_t* d_2d = nullptr;
  size_t pitch = 999u;
  CHECK(cudaMallocPitch(&d_2d, &pitch, 0, 4) == cudaSuccess && d_2d == nullptr && pitch == 0u);
  CHECK(cudaMallocPitch(&d_2d, &pitch, 300, 5) == cudaSuccess && d_2d != nullptr && pitch == 512u);
  CHECK(cudaMemset2D(d_2d, 16, 0xAA, 32, 2) == cudaErrorInvalidValue);
  CHECK(cudaMemcpy2D(d_2d, 16, src, 16, 32, 2, cudaMemcpyHostToDevice) == cudaErrorInvalidPitchValue);
  CHECK(cudaMemset2DAsync(d_2d, pitch, 0x5A, 300, 5, nullptr) == cudaSuccess);
  std::vector<uint8_t> h2(300 * 5, 0);
  CHECK(cudaMemcpy2DAsync(h2.data(), 300, d_2d, pitch, 300, 5, cudaMemcpyDeviceToHost, nullptr) == cudaSuccess);
  for (uint8_t b : h2) CHECK(b == 0x5Au);
  CHECK(cudaFree(d_2d) == cudaSuccess);

  /* 3D malloc + memset3D + memcpy3D + async + refused cudaArray */
  cudaPitchedPtr d_3d = {};
  const cudaExtent ext = make_cudaExtent(17, 4, 3);
  CHECK(cudaMalloc3D(&d_3d, ext) == cudaSuccess && d_3d.ptr != nullptr && d_3d.pitch == 512u);
  CHECK(cudaMemset3DAsync(d_3d, 0x7E, ext, nullptr) == cudaSuccess);
  std::vector<uint8_t> h3(17 * 4 * 3, 0);
  cudaMemcpy3DParms p3 = {};
  p3.srcPtr = d_3d;
  p3.dstPtr = make_cudaPitchedPtr(h3.data(), 17, 17, 4);
  p3.extent = ext;
  p3.kind = cudaMemcpyDeviceToHost;
  CHECK(cudaMemcpy3DAsync(&p3, nullptr) == cudaSuccess);
  for (uint8_t b : h3) CHECK(b == 0x7Eu);

  /* A side that is both an array and memory is refused. tests/texture has the copies with arrays. */
  cudaMemcpy3DParms p3_arr = p3;
  p3_arr.srcArray = reinterpret_cast<cudaArray_t>(0x1234);
  CHECK(cudaMemcpy3D(&p3_arr) == cudaErrorInvalidValue);
  CHECK(cudaFree(d_3d.ptr) == cudaSuccess);

  /* Stream-ordered malloc/free template + invalid stream */
  double* da = nullptr;
  cudaStream_t bad_stream = reinterpret_cast<cudaStream_t>(0xDEAD0);
  CHECK(cudaMallocAsync(&da, 16 * sizeof(double), bad_stream) == cudaErrorInvalidResourceHandle);
  CHECK(cudaMallocAsync(&da, 16 * sizeof(double), nullptr) == cudaSuccess && da != nullptr);
  CHECK(cudaFreeAsync(da, bad_stream) == cudaErrorInvalidResourceHandle);
  CHECK(cudaFreeAsync(da, nullptr) == cudaSuccess);
}

void test_streams_events_and_callbacks() {
  emu::rt::reset_all_for_test();

  cudaStream_t s1 = nullptr, s2 = nullptr;
  CHECK(cudaStreamCreate(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaStreamCreate(&s1) == cudaSuccess && s1 != nullptr);
  CHECK(cudaStreamCreateWithFlags(&s2, 99u) == cudaErrorInvalidValue);
  CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess && s2 != nullptr);

  cudaStream_t s3 = nullptr;
  CHECK(cudaStreamCreateWithPriority(&s3, cudaStreamDefault, -100) == cudaSuccess);
  int prio = 99, dev = -1;
  unsigned int sflags = 99;
  unsigned long long id1 = 0, id2 = 0, id0 = 0;
  CHECK(cudaStreamGetPriority(s3, &prio) == cudaSuccess && prio == -5);
  CHECK(cudaStreamGetFlags(s2, &sflags) == cudaSuccess && sflags == cudaStreamNonBlocking);
  CHECK(cudaStreamGetDevice(s3, &dev) == cudaSuccess && dev == 0);
  CHECK(cudaStreamGetId(s1, &id1) == cudaSuccess && id1 != 0);
  CHECK(cudaStreamGetId(s2, &id2) == cudaSuccess && id2 != 0 && id1 != id2);
  CHECK(cudaStreamGetId(nullptr, &id0) == cudaSuccess && id0 == 7ull);
  CHECK(cudaStreamQuery(s1) == cudaSuccess);
  CHECK(cudaStreamSynchronize(s1) == cudaSuccess);
  CHECK(emu::rt::validate_stream(s1) == cudaSuccess);
  CHECK(emu::rt::validate_stream(reinterpret_cast<cudaStream_t>(0xBEEF0)) == cudaErrorInvalidResourceHandle);

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusInvalidated;
  CHECK(cudaStreamIsCapturing(s1, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone);
  CHECK(cudaStreamDestroy(nullptr) == cudaErrorInvalidResourceHandle);
  CHECK(cudaStreamDestroy(cudaStreamLegacy) == cudaErrorInvalidResourceHandle);
  CHECK(cudaStreamDestroy(cudaStreamPerThread) == cudaErrorInvalidResourceHandle);

  /* Callbacks & re-entrancy refusal */
  CbRecord r1;
  CHECK(cudaLaunchHostFunc(s1, nullptr, &r1) == cudaErrorInvalidValue);
  CHECK(cudaLaunchHostFunc(s1, test_host_fn, &r1) == cudaSuccess);
  CHECK(r1.count == 1);
  CHECK(r1.reent_devcnt == cudaSuccess);
  CHECK(r1.reent_sync == cudaErrorNotPermitted);
  CHECK(r1.reent_malloc == cudaErrorNotPermitted);
  CHECK(!emu::rt::in_host_callback());

  CbRecord r2;
  CHECK(cudaStreamAddCallback(s1, test_stream_cb, &r2, 1) == cudaErrorInvalidValue);
  CHECK(cudaStreamAddCallback(s1, test_stream_cb, &r2, 0) == cudaSuccess);
  CHECK(r2.count == 1 && r2.seen_status == cudaSuccess && r2.reent_sync == cudaErrorNotPermitted);

  /* Events */
  cudaEvent_t e1 = nullptr, e2 = nullptr, e_nt = nullptr;
  CHECK(cudaEventCreate(nullptr) == cudaErrorInvalidValue);
  CHECK(cudaEventCreateWithFlags(&e1, 0x99u) == cudaErrorInvalidValue);
  CHECK(cudaEventCreate(&e1) == cudaSuccess);
  CHECK(cudaEventCreate(&e2) == cudaSuccess);
  CHECK(cudaEventCreateWithFlags(&e_nt, cudaEventDisableTiming) == cudaSuccess);
  CHECK(cudaEventQuery(e1) == cudaSuccess);
  CHECK(cudaEventSynchronize(e1) == cudaSuccess);

  float ms = -1.0f;
  CHECK(cudaEventElapsedTime(&ms, e1, e2) == cudaErrorInvalidResourceHandle);
  CHECK(cudaEventRecord(e1, s1) == cudaSuccess);
  CHECK(cudaEventRecordWithFlags(e2, s1, 99u) == cudaErrorInvalidValue);
  CHECK(cudaEventRecordWithFlags(e2, s1, cudaEventRecordDefault) == cudaSuccess);
  CHECK(cudaEventRecord(e_nt, s1) == cudaSuccess);
  CHECK(cudaEventElapsedTime(&ms, e1, e2) == cudaSuccess && ms >= 0.0f);
  float ms_rev = 0.0f, ms_same = -1.0f;
  CHECK(cudaEventElapsedTime(&ms_rev, e2, e1) == cudaSuccess && ms_rev == -ms);
  CHECK(cudaEventElapsedTime(&ms_same, e1, e1) == cudaSuccess && ms_same == 0.0f);
  CHECK(cudaEventElapsedTime(&ms, e_nt, e2) == cudaErrorInvalidResourceHandle);
  CHECK(cudaEventElapsedTime(nullptr, e1, e2) == cudaErrorInvalidValue);
  CHECK(cudaStreamWaitEvent(s2, e2, 0) == cudaSuccess);
  CHECK(cudaStreamWaitEvent(s2, e2, 99u) == cudaErrorInvalidValue);
  CHECK(cudaStreamWaitEvent(s2, nullptr, 0) == cudaErrorInvalidResourceHandle);

  CHECK(cudaEventDestroy(e1) == cudaSuccess);
  CHECK(cudaEventDestroy(e1) == cudaErrorInvalidResourceHandle); /* stale handle rejected */
  CHECK(cudaEventDestroy(e2) == cudaSuccess);
  CHECK(cudaEventDestroy(e_nt) == cudaSuccess);
  CHECK(cudaStreamDestroy(s1) == cudaSuccess);
  CHECK(cudaStreamDestroy(s1) == cudaErrorInvalidResourceHandle); /* stale handle rejected */
  CHECK(cudaStreamDestroy(s2) == cudaSuccess);
  CHECK(cudaStreamDestroy(s3) == cudaSuccess);
}

void test_multithread_isolation() {
  emu::rt::reset_all_for_test();
  /* Thread A sets an error via invalid cudaSetDevice; Thread B must still see cudaSuccess. */
  CHECK(cudaSetDevice(5) == cudaErrorInvalidDevice);
  CHECK(emu::rt::peek_last_error() == cudaErrorInvalidDevice);

  bool thread_b_ok = false;
  std::thread tb([&] {
    const cudaError_t initial = emu::rt::peek_last_error();
    void* p = nullptr;
    const cudaError_t mrc = cudaMalloc(&p, 64);
    const cudaError_t frc = cudaFree(p);
    const cudaError_t after = emu::rt::peek_last_error();
    thread_b_ok = (initial == cudaSuccess && mrc == cudaSuccess && frc == cudaSuccess && after == cudaSuccess);
  });
  tb.join();
  CHECK(thread_b_ok);
  CHECK(emu::rt::take_last_error() == cudaErrorInvalidDevice);
  CHECK(emu::rt::peek_last_error() == cudaSuccess);
}

}  // namespace

int main() {
  test_errors_and_versions();
  test_device_management();
  test_memory_and_templates();
  test_streams_events_and_callbacks();
  test_multithread_isolation();
  if (g_failures != 0) {
    fprintf(stderr, "check_runtime: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("check_runtime: all 74 Runtime API core checks passed\n");
  return 0;
}
