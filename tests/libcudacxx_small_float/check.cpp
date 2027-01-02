// SPDX-License-Identifier: Apache-2.0
// libcu++ of CCCL 3.5 on the emulator's small-float classes: cuda::std::numeric_limits (max, min, lowest, epsilon, infinity, quiet_NaN,
// denorm_min) and isnan, isinf, isfinite, isnormal, signbit and fpclassify of every storage value, in the byte layout of gb10.cu.
// CUDA_EMU_LIMITS_ONLY leaves the classification out, so that a build with one CCCL family switched off still compiles.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cuda/std/limits>
#include <cuda/std/cmath>
#include <cstdio>
#include <cstring>

template <class T> static void report(const char* name, int n) {
  using L = cuda::std::numeric_limits<T>;
  const T values[7] = {L::max(), L::min(), L::lowest(), L::epsilon(), L::infinity(), L::quiet_NaN(), L::denorm_min()};
  unsigned char bytes[sizeof values];
  std::memcpy(bytes, values, sizeof bytes);
  std::printf("%s specialized %d limits", name, int(L::is_specialized));
  for (unsigned char b : bytes) std::printf(" %02x", b);
  std::printf(" classes ");
#ifndef CUDA_EMU_LIMITS_ONLY
  for (int s = 0; s < n; ++s) {
    T v;
    const unsigned u = s;
    std::memcpy(&v, &u, sizeof v);
    std::printf("%02x", unsigned(cuda::std::isnan(v) | cuda::std::isinf(v) << 1 | cuda::std::isfinite(v) << 2 | cuda::std::isnormal(v) << 3 |
                                 cuda::std::signbit(v) << 4 | cuda::std::fpclassify(v) << 5) & 0xff);
  }
#else
  (void)n;
  std::printf("-");
#endif
  std::printf("\n");
}

int main() {
  report<__nv_fp8_e4m3>("e4m3", 256);
  report<__nv_fp8_e5m2>("e5m2", 256);
  report<__nv_fp8_e8m0>("e8m0", 256);
  report<__nv_fp6_e2m3>("e2m3", 64);
  report<__nv_fp6_e3m2>("e3m2", 64);
  report<__nv_fp4_e2m1>("e2m1", 16);
}
