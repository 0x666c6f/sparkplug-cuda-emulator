// SPDX-License-Identifier: Apache-2.0
// emu::rt::refuse_beside_capture() next to a recording in each mode, called on the recording thread and on another
// one, and next to no recording. Beside it, the same for cuMemAlloc, which main already refuses with the same guard:
// the two have to agree. Prints "<who> <mode> <thread> <result>/<status>/<end>".
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <runtime_state.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;

static int guard() { return static_cast<int>(emu::rt::refuse_beside_capture()); }
static int alloc() {
  CUdeviceptr p = 0;
  const int r = cuMemAlloc(&p, 256);
  if (!r) OK(cuMemFree(p));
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
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  for (const char* who : {"guard", "cuMemAlloc"}) {
    const std::function<int()> f = who[0] == 'g' ? std::function<int()>(guard) : std::function<int()>(alloc);
    printf("%s none %d\n", who, f());
    for (int mode = 0; mode < 3; ++mode) {
      for (bool elsewhere : {false, true}) {
        CUstream s;
        OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
        const int r = on(elsewhere, f);
        CUstreamCaptureStatus st;
        OK(cuStreamIsCapturing(s, &st));
        CUgraph g = nullptr;
        const int e = cuStreamEndCapture(s, &g);
        if (!e) OK(cuGraphDestroy(g));
        OK(cuStreamDestroy(s));
        printf("%s %d %d %d/%d/%d\n", who, mode, elsewhere ? 1 : 0, r, static_cast<int>(st), e);
      }
    }
  }
  // Two recordings, global and relaxed: only the global one ends. The last error is left to the caller.
  CUstream s[2];
  OK(cuStreamCreate(&s[0], CU_STREAM_NON_BLOCKING));
  OK(cuStreamCreate(&s[1], CU_STREAM_NON_BLOCKING));
  OK(cuStreamBeginCapture(s[0], CU_STREAM_CAPTURE_MODE_GLOBAL));
  OK(cuStreamBeginCapture(s[1], CU_STREAM_CAPTURE_MODE_RELAXED));
  (void)emu::rt::take_last_error();
  const int r = guard();
  const int last = static_cast<int>(emu::rt::peek_last_error());
  CUstreamCaptureStatus st0, st1;
  OK(cuStreamIsCapturing(s[0], &st0));
  OK(cuStreamIsCapturing(s[1], &st1));
  CUgraph g = nullptr;
  const int e0 = cuStreamEndCapture(s[0], &g);
  if (!e0) OK(cuGraphDestroy(g));
  const int e1 = cuStreamEndCapture(s[1], &g);
  if (!e1) OK(cuGraphDestroy(g));
  printf("two %d %d%d end %d %d last_error %d\n", r, static_cast<int>(st0), static_cast<int>(st1), e0, e1, last);
  return 0;
}
