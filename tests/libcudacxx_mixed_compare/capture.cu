// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU. Nothing of the emulator is in this file. An answer that no thread wrote is an error.
#include <cuda_runtime.h>
#include <stdlib.h>
#include "operands.h"

#define X(name, question) template <class T, class U> __global__ void run_##name(int* out, const T* a, const U* b) { const int i = blockIdx.x * blockDim.x + threadIdx.x; const T x = a[i / kOperands]; const U y = b[i % kOperands]; out[i] = int(question); }
QUESTIONS(X)
#undef X
#define X(name, question) __global__ void class_##name(int* out, const double* a) { const double x = a[threadIdx.x]; out[threadIdx.x] = int(question); }
CLASSES(X)
#undef X
static void ok(cudaError_t e) { if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3); }
template <class T> static T* operands() {
  T h[kOperands], *d;
  for (int i = 0; i < kOperands; ++i) h[i] = operand<T>(i);
  ok(cudaMalloc(&d, sizeof h)), ok(cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice));
  return d;
}
static int answer[kOperands * kOperands], *device;
static void clear() { ok(cudaMemset(device, 0xFF, sizeof answer)); }
static void show(const char* t, const char* u, const char* name, int n) {
  ok(cudaGetLastError()), ok(cudaMemcpy(answer, device, n * sizeof *answer, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) if (answer[i] < 0) fprintf(stderr, "%s has no answer\n", name), exit(4);
  line(t, u, name, answer, n);
}
template <class T, class U> static void ask(const char* t, const char* u) {
  const T* a = operands<T>();
  const U* b = operands<U>();
#define X(name, question) clear(), run_##name<<<kOperands, kOperands>>>(device, a, b), show(t, u, #name, kOperands * kOperands);
  QUESTIONS(X)
#undef X
}
int main() {
  ok(cudaMalloc(&device, sizeof answer));
#define P(T, U) ask<T, U>(#T, #U);
  PAIRS(P)
#undef P
  const double* a = operands<double>();
#define X(name, question) clear(), class_##name<<<1, kOperands>>>(device, a), show("double", "-", #name, kOperands);
  CLASSES(X)
#undef X
}
