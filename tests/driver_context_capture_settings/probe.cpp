// SPDX-License-Identifier: Apache-2.0
// cuCtxSetLimit and cuCtxSetCacheConfig made while a stream records. For each call and each recording mode (global, thread-local,
// relaxed), made on the recording thread or on another one, it prints the result, the state of the recording, the result of its
// end and whether the setting took effect. Then each call once with a bad argument, and the two getters, which do not touch a
// recording. Each call is in its own statement. One source for nvcc and the emulator.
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

static size_t limit(CUlimit which) {
  size_t v = 0;
  OK(cuCtxGetLimit(&v, which));
  return v;
}
static CUfunc_cache cache() {
  CUfunc_cache c = CU_FUNC_CACHE_PREFER_NONE;
  OK(cuCtxGetCacheConfig(&c));
  return c;
}

struct Call {
  const char* name;
  std::function<void()> before;        // not while the stream records
  std::function<int()> run;            // the call
  std::function<std::string()> check;  // after the recording: what the call did
};

static size_t got;
static CUfunc_cache got_cache;

static std::vector<Call> calls() {
  return {
      {"cuCtxSetLimit_stack", [] { OK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024)); },
       [] { return static_cast<int>(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 4096)); },
       [] { return std::string(limit(CU_LIMIT_STACK_SIZE) == 4096 ? "set" : "unset"); }},
      {"cuCtxSetLimit_fifo", [] { OK(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, size_t(1) << 20)); },
       [] { return static_cast<int>(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, size_t(1) << 21)); },
       [] { return std::string(limit(CU_LIMIT_PRINTF_FIFO_SIZE) == size_t(1) << 21 ? "set" : "unset"); }},
      {"cuCtxSetCacheConfig", [] { OK(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_NONE)); },
       [] { return static_cast<int>(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_L1)); },
       [] { return std::string(cache() == CU_FUNC_CACHE_PREFER_L1 ? "set" : "unset"); }},
      {"cuCtxGetLimit", [] { got = 7; }, [] { return static_cast<int>(cuCtxGetLimit(&got, CU_LIMIT_STACK_SIZE)); },
       [] { return std::string(got == 7 ? "kept" : "written"); }},
      {"cuCtxGetCacheConfig", [] { got_cache = CUfunc_cache(9); }, [] { return static_cast<int>(cuCtxGetCacheConfig(&got_cache)); },
       [] { return std::string(got_cache == CUfunc_cache(9) ? "kept" : "written"); }},
  };
}

// The same calls with one bad argument: is the recording ended before the arguments are looked at?
static std::vector<std::pair<const char*, std::function<int()>>> bad_calls() {
  return {
      {"cuCtxSetLimit_unknown_limit", [] { return static_cast<int>(cuCtxSetLimit(CUlimit(99), 4096)); }},
      {"cuCtxSetLimit_l2_fetch_256", [] { return static_cast<int>(cuCtxSetLimit(CU_LIMIT_MAX_L2_FETCH_GRANULARITY, 256)); }},
      {"cuCtxSetCacheConfig_unknown", [] { return static_cast<int>(cuCtxSetCacheConfig(CUfunc_cache(9))); }},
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
  CUdevice dev;
  OK(cuDeviceGet(&dev, 0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  for (const Call& c : calls()) {
    printf("%s", c.name);
    c.before();
    const int outside = c.run();
    const std::string effect = c.check();
    printf(" outside %d:%s", outside, effect.c_str());
    for (int mode = 0; mode < 3; ++mode) {
      for (bool elsewhere : {false, true}) {
        c.before();
        CUstream s;
        OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
        const int r = on(elsewhere, c.run);
        const int st = status(s);
        const int e = end(s);
        const std::string done = c.check();
        printf(" %d/%d/%d:%s", r, st, e, done.c_str());
        OK(cuStreamDestroy(s));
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
  // A recording in another context: does a setting of this context end it?
  CUcontext other = nullptr;
  CUctxCreateParams params{};
  OK(cuCtxCreate(&other, &params, 0, dev));  // now current
  for (int mode = 0; mode < 3; ++mode) {
    for (int which = 0; which < 2; ++which) {
      OK(cuCtxSetCurrent(other));
      CUstream s;
      OK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
      OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
      OK(cuCtxSetCurrent(ctx));
      const int r = which ? static_cast<int>(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_SHARED)) : static_cast<int>(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 2048));
      OK(cuCtxSetCurrent(other));
      const int st = status(s);
      const int e = end(s);
      printf("other context %s mode %d %d/%d/%d\n", which ? "cuCtxSetCacheConfig" : "cuCtxSetLimit", mode, r, st, e);
      OK(cuStreamDestroy(s));
    }
  }
  OK(cuCtxSetCurrent(ctx));
  OK(cuCtxDestroy(other));
  OK(cuCtxSetCurrent(ctx));
  OK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024));
  OK(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_NONE));
  return 0;
}
