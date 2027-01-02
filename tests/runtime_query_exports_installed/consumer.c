/* SPDX-License-Identifier: Apache-2.0
 * C host code, not C++, against the installed runtime: cudaGetLastError, cudaPeekAtLastError, cudaDeviceGetAttribute and cudaGetDeviceProperties by
 * CUDA's names and C linkage. It prints lines that GB10 records already hold (tests/device_queries, tests/device_names, tests/device_management_installed).
 * --wrong: device 0 where 1 is asked, attribute 11 where 10 is, and no failure before "then a device attribute". */
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char** argv) {
  const int wrong = argc > 1 && strcmp(argv[1], "--wrong") == 0;
  struct cudaDeviceProp p;
  int v = 0;
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return 2;
  printf("layout %zu %zu\n", sizeof(struct cudaDeviceProp), (size_t)_Alignof(struct cudaDeviceProp));
  printf("totalGlobalMem %zu %zu %zu\n", offsetof(struct cudaDeviceProp, totalGlobalMem), sizeof p.totalGlobalMem, p.totalGlobalMem);
  printf("sharedMemPerBlock %zu %zu %zu\n", offsetof(struct cudaDeviceProp, sharedMemPerBlock), sizeof p.sharedMemPerBlock, p.sharedMemPerBlock);
  printf("warpSize %zu %zu %d\n", offsetof(struct cudaDeviceProp, warpSize), sizeof p.warpSize, p.warpSize);
  printf("maxGridSize %zu %zu %d %d %d\n", offsetof(struct cudaDeviceProp, maxGridSize), sizeof p.maxGridSize, p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
  printf("major %zu %zu %d\n", offsetof(struct cudaDeviceProp, major), sizeof p.major, p.major);
  printf("minor %zu %zu %d\n", offsetof(struct cudaDeviceProp, minor), sizeof p.minor, p.minor);
  printf("multiProcessorCount %zu %zu %d\n", offsetof(struct cudaDeviceProp, multiProcessorCount), sizeof p.multiProcessorCount, p.multiProcessorCount);
  static const int ids[] = {1, 10, 16};
  for (int i = 0; i < 3; ++i) {
    const int id = ids[i];
    v = -1234567;
    const int r = (int)cudaDeviceGetAttribute(&v, (enum cudaDeviceAttr)(id + (wrong && id == 10)), 0);
    printf("attr %d 0 0 %d %d\n", id, v, r);
  }
  {
    const int a = (int)cudaGetDeviceProperties(&p, wrong ? 0 : 1);
    const int b = (int)cudaGetLastError();
    const int c = (int)cudaGetLastError();
    printf("wrong device %d %d %d\n", a, b, c);
  }
  {
    const int a = (int)cudaDeviceGetAttribute(&v, (enum cudaDeviceAttr)200, 0);
    const int b = (int)cudaGetLastError();
    const int c = (int)cudaDeviceGetAttribute(&v, cudaDevAttrWarpSize, -1);
    printf("wrong attribute %d %d %d\n", a, b, c);
    cudaGetLastError();
  }
  if (!wrong) cudaDeviceGetAttribute(&v, (enum cudaDeviceAttr)0, 0);  /* a failure: 1 */
  {
    const int a = (int)cudaDeviceGetAttribute(&v, cudaDevAttrWarpSize, 0);
    printf("then a device attribute: %d, last %d\n", a, (int)cudaGetLastError());
  }
  {
    const int a = (int)cudaSetDevice(wrong ? 0 : 1);
    const int peek = (int)cudaPeekAtLastError();
    const int last = (int)cudaGetLastError();
    printf("set device 1: error %d, last %d\n", a, last);
    if (peek != last || cudaGetLastError() != cudaSuccess) return 3;  /* peek keeps it, and the second take finds none */
  }
  return 0;
}
