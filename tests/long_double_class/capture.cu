// capture < words: __signbitl, __finitel, __isinfl and __isnanl of each double word as a long double, on a GB10 (nvcc makes a long double a double in device code)
#include <cstdio>
#include <math.h>
__global__ void k(const unsigned long long* w, int n, int* r) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const long double x = __longlong_as_double(w[i]);
  r[4 * i] = __signbitl(x); r[4 * i + 1] = __finitel(x); r[4 * i + 2] = __isinfl(x); r[4 * i + 3] = __isnanl(x);
}
int main() {
  static unsigned long long w[256]; static int r[1024]; int n = 0; while (n < 256 && scanf("%llx", w + n) == 1) ++n;
  unsigned long long* dw; int* dr; cudaMalloc(&dw, n * 8); cudaMalloc(&dr, n * 16); cudaMemcpy(dw, w, n * 8, cudaMemcpyHostToDevice);
  k<<<(n + 63) / 64, 64>>>(dw, n, dr); if (cudaMemcpy(r, dr, n * 16, cudaMemcpyDeviceToHost)) return 3;
  for (int i = 0; i < n; i++) printf("%016llX %d %d %d %d\n", w[i], r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
}
