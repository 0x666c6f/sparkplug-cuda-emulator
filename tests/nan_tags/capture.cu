// SPDX-License-Identifier: Apache-2.0
// capture < tags: nanf and nan of each line as tag, on a GB10, as captured for tags.txt. Nothing of the emulator is in this file.
#include <cstdio>
#include <cstring>
#include <math.h>
__global__ void k(const char* s, const int* at, int n, unsigned* f, unsigned long long* d) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  f[i] = __float_as_uint(nanf(s + at[i])); d[i] = __double_as_longlong(nan(s + at[i]));
}
int main() {
  static char s[1 << 16], line[256]; static int at[512]; int n = 0, used = 0;
  while (fgets(line, sizeof line, stdin) && n < 512) { line[strcspn(line, "\n")] = 0; at[n++] = used; strcpy(s + used, line); used += strlen(line) + 1; }
  char* ds; int* da; unsigned* df; unsigned long long* dd; static unsigned f[512]; static unsigned long long d[512];
  cudaMalloc(&ds, used); cudaMalloc(&da, n * 4); cudaMalloc(&df, n * 4); cudaMalloc(&dd, n * 8);
  cudaMemcpy(ds, s, used, cudaMemcpyHostToDevice); cudaMemcpy(da, at, n * 4, cudaMemcpyHostToDevice);
  k<<<(n + 63) / 64, 64>>>(ds, da, n, df, dd);
  if (cudaMemcpy(f, df, n * 4, cudaMemcpyDeviceToHost) || cudaMemcpy(d, dd, n * 8, cudaMemcpyDeviceToHost)) return 3;
  for (int i = 0; i < n; i++) printf("%08X %016llX \"%s\"\n", f[i], d[i], s + at[i]);
}
