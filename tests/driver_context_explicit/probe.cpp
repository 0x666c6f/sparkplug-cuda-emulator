// SPDX-License-Identifier: Apache-2.0
// cuCtxGetDevice_v2 and cuCtxSynchronize_v2 of CUDA 13, which name their context. Without an argument: the cases that
// keep the process alive, one line each. With "preinit", "destroyed" or "never": one case that may not, alone.
// One source for nvcc and the emulator.
#include <cuda.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext primary, other;
static CUdevice dev;

static void get(const char* name, CUcontext c) {
  CUdevice d = -7;
  const int r = cuCtxGetDevice_v2(&d, c);
  printf("get %s %d %d\n", name, r, d);
}
static void sync(const char* name, CUcontext c) {
  const int r = cuCtxSynchronize_v2(c);
  printf("sync %s %d\n", name, r);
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

// cuCtxSetCurrent(NULL) only pops the top of the stack: pop until nothing is current.
static void no_current() {
  CUcontext c = nullptr;
  while (cuCtxGetCurrent(&c) == CUDA_SUCCESS && c) OK(cuCtxPopCurrent(&c));
}

static std::atomic<int> done{0};
static void CUDA_CB slow(void*) {
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  done = 1;
}
static int in_callback[4];
static void CUDA_CB inside(void*) {
  CUdevice d = -7;
  in_callback[0] = cuCtxGetDevice_v2(&d, nullptr);
  in_callback[1] = d;
  in_callback[2] = cuCtxSynchronize_v2(nullptr);
  in_callback[3] = cuCtxSynchronize_v2(other);
}

int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : "";
  if (!strcmp(only, "preinit")) {
    CUdevice d = -7;
    const int g = cuCtxGetDevice_v2(&d, nullptr);
    const int s = cuCtxSynchronize_v2(nullptr);
    printf("preinit get %d %d sync %d\n", g, d, s);
    return 0;
  }
  if (!strcmp(only, "noprimary") || !strcmp(only, "nocontext")) {
    OK(cuInit(0));
    OK(cuDeviceGet(&dev, 0));
    CUcontext made = nullptr;
    if (!strcmp(only, "noprimary")) {
      CUctxCreateParams params{};
      OK(cuCtxCreate(&made, &params, 0, dev));
    }
    no_current();
    CUdevice d = -7;
    const int g = cuCtxGetDevice_v2(&d, nullptr);
    const int s = cuCtxSynchronize_v2(nullptr);
    unsigned int flags = 9;
    int active = -1;
    OK(cuDevicePrimaryCtxGetState(dev, &flags, &active));
    printf("%s get %d %d sync %d primary_active %d\n", only, g, d, s, active);
    if (made) OK(cuCtxDestroy(made));
    return 0;
  }
  OK(cuInit(0));
  OK(cuDeviceGet(&dev, 0));
  OK(cuDevicePrimaryCtxRetain(&primary, 0));
  OK(cuCtxSetCurrent(primary));
  if (!strcmp(only, "destroyed")) {
    CUcontext gone = nullptr;
    CUctxCreateParams params{};
    OK(cuCtxCreate(&gone, &params, 0, dev));
    OK(cuCtxDestroy(gone));
    OK(cuCtxSetCurrent(primary));
    CUdevice d = -7;
    const int g = cuCtxGetDevice_v2(&d, gone);
    const int s = cuCtxSynchronize_v2(gone);
    printf("destroyed get %d %d sync %d\n", g, d, s);
    return 0;
  }
  if (!strcmp(only, "never")) {
    CUdevice d = -7;
    const CUcontext never = reinterpret_cast<CUcontext>(static_cast<uintptr_t>(0x1000));
    const int g = cuCtxGetDevice_v2(&d, never);
    const int s = cuCtxSynchronize_v2(never);
    printf("never get %d %d sync %d\n", g, d, s);
    return 0;
  }
  CUctxCreateParams params{};
  OK(cuCtxCreate(&other, &params, 0, dev));  // now current
  OK(cuCtxSetCurrent(primary));
  get("primary", primary);
  get("null", nullptr);
  get("other", other);
  {
    const int r = cuCtxGetDevice_v2(nullptr, primary);
    printf("get null_output %d\n", r);
  }
  sync("primary", primary);
  sync("null", nullptr);
  sync("other", other);

  // no current context
  no_current();
  get("no_current_null", nullptr);
  get("no_current_primary", primary);
  get("no_current_other", other);
  sync("no_current_null", nullptr);
  sync("no_current_primary", primary);
  sync("no_current_other", other);
  OK(cuCtxSetCurrent(primary));

  // work in the other context, synchronized by name from the primary one
  {
    CUstream s = nullptr;
    OK(cuCtxSetCurrent(other));
    OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    done = 0;
    OK(cuLaunchHostFunc(s, slow, nullptr));
    OK(cuCtxSetCurrent(primary));
    const int r = cuCtxSynchronize_v2(other);
    const int finished = done.load();
    printf("work other sync %d done %d\n", r, finished);
    OK(cuCtxSetCurrent(other));
    OK(cuStreamSynchronize(s));
    OK(cuStreamDestroy(s));
    OK(cuCtxSetCurrent(primary));
  }

  // from a host callback
  {
    CUstream s = nullptr;
    OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    OK(cuLaunchHostFunc(s, inside, nullptr));
    OK(cuStreamSynchronize(s));
    OK(cuStreamDestroy(s));
    printf("callback get %d %d sync %d other %d\n", in_callback[0], in_callback[1], in_callback[2], in_callback[3]);
  }

  // a recording in the primary context, and one in the other; which does each synchronize end?
  for (int mode = 0; mode < 3; ++mode) {
    for (int target = 0; target < 3; ++target) {  // primary, other, null (current: primary)
      CUstream s[2];
      OK(cuCtxSetCurrent(primary));
      OK(cuStreamCreate(&s[0], CU_STREAM_NON_BLOCKING));
      OK(cuStreamBeginCapture(s[0], static_cast<CUstreamCaptureMode>(mode)));
      OK(cuCtxSetCurrent(other));
      OK(cuStreamCreate(&s[1], CU_STREAM_NON_BLOCKING));
      OK(cuStreamBeginCapture(s[1], static_cast<CUstreamCaptureMode>(mode)));
      OK(cuCtxSetCurrent(primary));
      const CUcontext which = target == 0 ? primary : target == 1 ? other : nullptr;
      const int r = cuCtxSynchronize_v2(which);
      const int st0 = status(s[0]);
      const int st1 = status(s[1]);
      const int e0 = end(s[0]);
      OK(cuCtxSetCurrent(other));
      const int e1 = end(s[1]);
      printf("capture mode %d target %d %d %d%d end %d %d\n", mode, target, r, st0, st1, e0, e1);
      OK(cuStreamDestroy(s[1]));
      OK(cuCtxSetCurrent(primary));
      OK(cuStreamDestroy(s[0]));
    }
  }
  // a recording in the primary context, no current context, and a synchronize of NULL
  for (int mode = 0; mode < 3; ++mode) {
    CUstream s = nullptr;
    OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
    no_current();
    const int r = cuCtxSynchronize_v2(nullptr);
    OK(cuCtxSetCurrent(primary));
    const int st = status(s);
    const int e = end(s);
    printf("capture no_current mode %d %d %d end %d\n", mode, r, st, e);
    OK(cuStreamDestroy(s));
  }
  // a recording, and a synchronize of the same context from another thread with no current context
  for (int mode = 0; mode < 3; ++mode) {
    CUstream s = nullptr;
    OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
    int r = -1;
    std::thread([&] { r = cuCtxSynchronize_v2(primary); }).join();
    const int st = status(s);
    const int e = end(s);
    printf("capture thread mode %d %d %d end %d\n", mode, r, st, e);
    OK(cuStreamDestroy(s));
  }
  OK(cuCtxDestroy(other));
  return 0;
}
