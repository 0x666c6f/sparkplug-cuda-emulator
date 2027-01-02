// SPDX-License-Identifier: Apache-2.0
// cudaChooseDevice: return code, the device it writes, and the current device, on a GB10 and in the emulator.
// Same source for nvcc and for the emulator. Prints one line per case.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

static void show(const char* name, cudaError_t r, int device) {
  int current = -9;
  const cudaError_t c = cudaGetDevice(&current);
  std::printf("%s %d %d current %d %d\n", name, int(r), device, int(c), current);
}

static cudaDeviceProp blank() {
  cudaDeviceProp p;
  std::memset(&p, 0, sizeof p);
  return p;
}

static int inside = -7;
static cudaError_t inside_result = cudaSuccess;
static void CUDART_CB callback(void*) {
  cudaDeviceProp p = blank();
  inside_result = cudaChooseDevice(&inside, &p);
}

int main() {
  // Each call before the show that reads d: the order of a function's arguments is not defined, and an x86 compiler takes them from the right.
  int d = -7;
  cudaDeviceProp p = blank();
  { const cudaError_t r = cudaChooseDevice(&d, &p); show("first_zero", r, d); }
  d = -7; { const cudaError_t r = cudaChooseDevice(&d, nullptr); show("null_prop", r, d); }
  { const cudaError_t r = cudaChooseDevice(nullptr, &p); show("null_device", r, -7); }
  { const cudaError_t r = cudaChooseDevice(nullptr, nullptr); show("both_null", r, -7); }
  const struct { const char* name; int major, minor; } versions[] = {
      {"sm_121", 12, 1}, {"sm_120", 12, 0}, {"sm_99_9", 99, 9}, {"sm_1_0", 1, 0}, {"negative", -1, -1}};
  for (const auto& v : versions) {
    p = blank(); p.major = v.major; p.minor = v.minor; d = -7;
    { const cudaError_t r = cudaChooseDevice(&d, &p); show(v.name, r, d); }
  }
  p = blank(); std::strcpy(p.name, "no such device"); p.totalGlobalMem = ~size_t(0); p.multiProcessorCount = 1 << 30; d = -7;
  { const cudaError_t r = cudaChooseDevice(&d, &p); show("impossible", r, d); }
  p = blank(); std::memset(&p, 0xff, sizeof p); d = -7;
  { const cudaError_t r = cudaChooseDevice(&d, &p); show("all_ones", r, d); }
  cudaError_t r = cudaLaunchHostFunc(nullptr, callback, nullptr);
  const cudaError_t s = cudaStreamSynchronize(nullptr);
  std::printf("callback %d %d %d %d\n", int(r), int(s), int(inside_result), inside);
  return 0;
}
