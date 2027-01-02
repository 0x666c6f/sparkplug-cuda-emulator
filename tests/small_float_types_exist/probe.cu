// SPDX-License-Identifier: Apache-2.0
// CUDA's FP8, FP6 and FP4 headers announce their types with __CUDA_FP8_TYPES_EXIST__,
// __CUDA_FP6_TYPES_EXIST__ and __CUDA_FP4_TYPES_EXIST__. Code written for CUDA tests
// these macros to choose its small-float path, so each conversion below runs only
// when its macro is defined; otherwise the word is 0xee.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <cstdio>

#define SPELL_(x) #x
#define SPELL(x) SPELL_(x)

namespace {
constexpr unsigned word_count = 11;

#ifdef __CUDACC__
__host__ __device__
#endif
unsigned flags() {
  unsigned mask = 0;
#if defined(__CUDA_FP8_TYPES_EXIST__)
  mask |= 1;
#endif
#if defined(__CUDA_FP6_TYPES_EXIST__)
  mask |= 2;
#endif
#if defined(__CUDA_FP4_TYPES_EXIST__)
  mask |= 4;
#endif
  return mask;
}

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(unsigned* out) {
  out[0] = flags();
  // Each macro expands to nothing, so its spelling is the empty string.
  out[1] = sizeof(SPELL(__CUDA_FP8_TYPES_EXIST__)) + 16 * sizeof(SPELL(__CUDA_FP6_TYPES_EXIST__)) +
           256 * sizeof(SPELL(__CUDA_FP4_TYPES_EXIST__));
  for (unsigned i = 2; i < word_count; ++i) out[i] = 0xee;
#if defined(__CUDA_FP8_TYPES_EXIST__)
  out[2] = __nv_fp8_e4m3(1.75f).__x;
  out[3] = __nv_fp8_e5m2(-3.5f).__x;
  out[4] = __nv_fp8_e8m0(0.75f).__x;
  out[5] = __nv_fp8_ue5m3(3.0f).__x;
#endif
#if defined(__CUDA_FP6_TYPES_EXIST__)
  out[6] = __nv_fp6_e2m3(-1.25f).__x;
  out[7] = __nv_fp6_e3m2(5.0f).__x;
#endif
#if defined(__CUDA_FP4_TYPES_EXIST__)
  out[8] = __nv_fp4_e2m1(-6.0f).__x;
  out[9] = __nv_fp4_e2m1(2.5f).__x;
  out[10] = __nv_fp4x2_e2m1(float2{0.25f, -0.75f}).__x;
#endif
}

#ifdef __CUDACC__
__global__ void capture(unsigned* out) { convert(out); }
#endif
}  // namespace

int main() {
  unsigned words[word_count];
#ifdef __CUDACC__
  unsigned* device_words = nullptr;
  if (cudaMalloc(&device_words, sizeof(words)) != cudaSuccess) return 1;
  capture<<<1, 1>>>(device_words);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(words, device_words, sizeof(words), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device_words) != cudaSuccess) return 2;
#else
  convert(words);
#endif
  std::printf("%x\n", flags());
  for (unsigned word : words) std::printf("%x\n", word);
}
