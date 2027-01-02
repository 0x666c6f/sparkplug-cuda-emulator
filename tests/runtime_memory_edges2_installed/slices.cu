// Which bytes cudaMemset3D writes when it returns an error: device buffers of 2048 (and 4096) bytes, pitch 512, value 0x71.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
static void runs(const unsigned char* b, size_t n) {
  size_t i = 0;
  while (i < n) { if (b[i] != 0x71) { ++i; continue; } size_t j = i; while (j < n && b[j] == 0x71) ++j; printf(" [%zu,%zu)", i, j); i = j; }
  printf("\n");
}
static void one(size_t bytes, size_t ysize, size_t w, size_t h, size_t d) {
  void* p = nullptr; cudaMalloc(&p, bytes);
  static unsigned char host[8192];
  cudaMemset(p, 0, bytes); cudaDeviceSynchronize();
  const int e = int(cudaMemset3D(make_cudaPitchedPtr(p, 512, 256, ysize), 0x71, make_cudaExtent(w, h, d)));
  const int l = int(cudaGetLastError());
  const int s = int(cudaDeviceSynchronize());
  cudaMemcpy(host, p, bytes, cudaMemcpyDeviceToHost);
  printf("bytes %zu ysize %zu extent %zu %zu %zu: error %d last %d sync %d set", bytes, ysize, w, h, d, e, l, s);
  runs(host, bytes);
  cudaFree(p);
}
int main() {
  cudaFree(nullptr);
  one(2048, 3, 64, 2, 2); one(4096, 3, 64, 2, 2); one(2048, 3, 64, 2, 1); one(2048, 2, 64, 3, 1); one(2048, 4, 64, 2, 2);
  one(4096, 4, 64, 2, 2); one(2048, 1, 64, 2, 2); one(2048, 0, 64, 2, 2); one(2048, 2, 64, 2, 2); one(4096, 3, 64, 3, 2); one(4096, 1, 64, 1, 3);
  return 0;
}
