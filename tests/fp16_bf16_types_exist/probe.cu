// SPDX-License-Identifier: Apache-2.0
// CUDA's FP16 and BF16 headers announce their types with __CUDA_FP16_TYPES_EXIST__
// and __CUDA_BF16_TYPES_EXIST__. Code written for CUDA tests these macros to choose
// its half/bf16 path, so each conversion below runs only when its macro is defined;
// otherwise the word is 0xee.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdio>

#define SPELL_(x) #x
#define SPELL(x) SPELL_(x)

namespace {
constexpr unsigned word_count = 4;

#ifdef __CUDACC__
__host__ __device__
#endif
unsigned flags() {
  unsigned mask = 0;
#if defined(__CUDA_FP16_TYPES_EXIST__)
  mask |= 1;
#endif
#if defined(__CUDA_BF16_TYPES_EXIST__)
  mask |= 2;
#endif
  return mask;
}

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(unsigned* out) {
  out[0] = flags();
  // Each macro expands to nothing, so its spelling is the empty string.
  out[1] = sizeof(SPELL(__CUDA_FP16_TYPES_EXIST__)) +
           256 * sizeof(SPELL(__CUDA_BF16_TYPES_EXIST__));
  for (unsigned i = 2; i < word_count; ++i) out[i] = 0xee;
#if defined(__CUDA_FP16_TYPES_EXIST__)
  out[2] = __half_as_ushort(__float2half_rn(1.75f));
#endif
#if defined(__CUDA_BF16_TYPES_EXIST__)
  out[3] = __bfloat16_as_ushort(__float2bfloat16_rn(1.75f));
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
