#include <cuda/std/numeric>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
template <class T, class V> __global__ void lib(T* p, int n, V s) { cuda::std::iota(p, p + n, s); }
template <class T, class V> __global__ void loop(T* p, int n, V s) { for (int i = 0; i < n; ++i, ++s) p[i] = s; }
template <class T, class V> __global__ void assign(T* p, int n, V s) { for (int i = 0; i < n; ++i, s = V(s + 1)) p[i] = s; }
template <class T, class V> void run(const char* what, V s) { T* d; cudaMalloc(&d, 64); T h[8];
  auto show = [&](const char* k) { cudaMemcpy(h, d, 8 * sizeof(T), cudaMemcpyDeviceToHost); printf("%s %s:", what, k); for (T x : h) printf(" %d", int(x)); puts(""); };
  lib<T, V><<<1, 1>>>(d, 8, s); show("iota"); loop<T, V><<<1, 1>>>(d, 8, s); show("++"); assign<T, V><<<1, 1>>>(d, 8, s); show("s = V(s + 1)"); }
int main() { run<int16_t, int8_t>("i16 from i8 126", 126); run<int32_t, int8_t>("i32 from i8 126", 126); run<int32_t, int16_t>("i32 from i16 32766", 32766); run<int32_t, uint8_t>("i32 from u8 254", 254); }
