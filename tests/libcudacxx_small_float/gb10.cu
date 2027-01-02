// GB10: cuda::std classification and numeric_limits of CUDA's small-float types, for every storage value; one line per type.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cuda/std/limits>
#include <cuda/std/cmath>
#include <cstdio>
#include <cstring>
template <class T> __global__ void k(unsigned char* o, int n) {
  int s = threadIdx.x + blockIdx.x * blockDim.x; if (s >= n) return; T v; unsigned u = s; memcpy(&v, &u, sizeof v);
  o[s] = cuda::std::isnan(v) | cuda::std::isinf(v) << 1 | cuda::std::isfinite(v) << 2 | cuda::std::isnormal(v) << 3 | cuda::std::signbit(v) << 4 | cuda::std::fpclassify(v) << 5; }
template <class T> __global__ void lim(unsigned char* o) { using L = cuda::std::numeric_limits<T>; T v[7] = {L::max(), L::min(), L::lowest(), L::epsilon(), L::infinity(), L::quiet_NaN(), L::denorm_min()}; memcpy(o, v, sizeof v); }
template <class T> void run(const char* name, int n) {
  unsigned char *d, h[65536], l[7 * sizeof(T)]; cudaMalloc(&d, 65536); k<T><<<(n + 255) / 256, 256>>>(d, n); cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost); lim<T><<<1, 1>>>(d); cudaMemcpy(l, d, sizeof l, cudaMemcpyDeviceToHost); cudaFree(d);
  unsigned long long x = 1469598103934665603ull; for (int i = 0; i < n; ++i) x = (x ^ h[i]) * 1099511628211ull;
  printf("%s n=%d classify_fnv=%016llx limits", name, n, x); for (unsigned i = 0; i < sizeof l; ++i) printf(" %02x", l[i]); printf(" first16"); for (int i = 0; i < 16 && i < n; ++i) printf(" %02x", h[i]); printf("\n");
  char f[256]; snprintf(f, sizeof f, "cls-%s.bin", name); FILE* fp = fopen(f, "wb"); fwrite(h, 1, n, fp); fclose(fp); }
int main() { run<__nv_fp8_e4m3>("e4m3", 256); run<__nv_fp8_e5m2>("e5m2", 256); run<__nv_fp8_e8m0>("e8m0", 256); run<__nv_fp6_e2m3>("e2m3", 64); run<__nv_fp6_e3m2>("e3m2", 64); run<__nv_fp4_e2m1>("e2m1", 16);
  run<__half>("half", 65536); run<__nv_bfloat16>("bf16", 65536); printf("err %d\n", (int)cudaGetLastError()); }
