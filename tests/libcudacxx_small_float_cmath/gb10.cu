// GB10: cuda::std::bit_cast, fabs, abs and copysign of CUDA's small-float classes over every storage value, copysign over every pair.
// One line per type: name, count, then the bytes in hex: for each value v: bit_cast<unsigned char>(v), fabs(v), abs(v); then copysign(v, s) for every v and s.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cstdio>
#include <vector>

template <class T> __host__ __device__ void answers(unsigned char* o, int n, int v) {
  const T x = cuda::std::bit_cast<T>((unsigned char)v);
  o[3 * v] = cuda::std::bit_cast<unsigned char>(x);
  o[3 * v + 1] = cuda::std::bit_cast<unsigned char>(cuda::std::fabs(x));
  o[3 * v + 2] = cuda::std::bit_cast<unsigned char>(cuda::std::abs(x));
  for (int s = 0; s < n; ++s) o[3 * n + v * n + s] = cuda::std::bit_cast<unsigned char>(cuda::std::copysign(x, cuda::std::bit_cast<T>((unsigned char)s)));
}
#ifdef __CUDACC__
template <class T> __global__ void kernel(unsigned char* o, int n) { int v = blockIdx.x * blockDim.x + threadIdx.x; if (v < n) answers<T>(o, n, v); }
#endif
template <class T> void run(const char* name, int n) {
  std::vector<unsigned char> h(3 * n + n * n);
#ifdef __CUDACC__
  unsigned char* d; cudaMalloc(&d, h.size()); kernel<T><<<(n + 63) / 64, 64>>>(d, n); cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost); cudaFree(d);
#else
  for (int v = 0; v < n; ++v) answers<T>(h.data(), n, v);
#endif
  std::printf("%s %d ", name, n); for (unsigned char b : h) std::printf("%02x", b); std::printf("\n");
}
int main() {
  run<__nv_fp8_e4m3>("e4m3", 256); run<__nv_fp8_e5m2>("e5m2", 256); run<__nv_fp8_e8m0>("e8m0", 256);
  run<__nv_fp6_e2m3>("e2m3", 64); run<__nv_fp6_e3m2>("e3m2", 64); run<__nv_fp4_e2m1>("e2m1", 16);
#ifdef __CUDACC__
  if (cudaGetLastError() != cudaSuccess) return 1;
#endif
}
