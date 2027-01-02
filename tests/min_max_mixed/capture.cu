// SPDX-License-Identifier: Apache-2.0
// capture > answers.bin    the words of mixed.h from a GPU, form after form. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include "mixed.h"
#define X(k, f, A, B) __global__ void run_##k(Words* r) { const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; r[i] = words(f(number<A>(i / kNumbers), number<B>(i % kNumbers))); }
FORMS(X)
#undef X
int main() {
  static Words r[kPairs];
  Words* a;
  if (cudaMalloc(&a, sizeof r) != cudaSuccess) return 3;
#define X(k, f, A, B) cudaMemset(a, 0xAB, sizeof r); run_##k<<<kPairs / 256, 256>>>(a); if (cudaMemcpy(r, a, sizeof r, cudaMemcpyDeviceToHost) != cudaSuccess || r[kPairs - 1].type == 0xABABABABu) return 4; fwrite(r, sizeof r, 1, stdout);
  FORMS(X)
}
