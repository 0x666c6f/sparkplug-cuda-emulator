// SPDX-License-Identifier: Apache-2.0
// Device-side launch on a GB10: cudaGetParameterBuffer, cudaLaunchDevice, the device-side cudaGetLastError/cudaPeekAtLastError.
// nvcc -std=c++17 -arch=sm_121a -rdc=true program.cu -lcudadevrt
#include <cuda_runtime.h>
#include <cstdio>

struct Args { int* out; int base; };
__global__ void child(int* out, int base) { out[blockIdx.x * blockDim.x + threadIdx.x] = base + int(blockIdx.x * blockDim.x + threadIdx.x); }

// codes[0..5] per parent thread 0: peek before, last before, launch status, peek after, last after, last again
__global__ void parent(int* out, int* codes, int mode) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  codes[0] = cudaPeekAtLastError(); codes[1] = cudaGetLastError();
  void* buffer = cudaGetParameterBuffer(alignof(Args), sizeof(Args));
  codes[6] = buffer != nullptr; codes[7] = int(reinterpret_cast<unsigned long long>(buffer) % 64);
  Args* a = static_cast<Args*>(buffer);
  if (a) { a->out = out; a->base = 1000; }
  dim3 grid(2), block(32);
  if (mode == 1) block = dim3(1025);          // too many threads
  if (mode == 2) grid = dim3(0);              // empty grid
  if (mode == 3) block = dim3(32, 32, 2);     // 2048 threads
  cudaStream_t stream = mode == 4 ? cudaStreamTailLaunch : mode == 5 ? cudaStreamFireAndForget : nullptr;  // 5: only in a device graph
  codes[2] = a ? cudaLaunchDevice((void*)child, buffer, grid, block, 0, stream) : -1;
  codes[3] = cudaPeekAtLastError(); codes[4] = cudaGetLastError(); codes[5] = cudaGetLastError();
}

int main() {
  int *out, *codes;
  cudaMalloc(&out, 64 * sizeof(int)); cudaMalloc(&codes, 8 * sizeof(int));
  for (int mode : {0, 1, 2, 3, 4, 5}) {
    cudaMemset(out, 0xff, 64 * sizeof(int)); cudaMemset(codes, 0xff, 8 * sizeof(int));
    cudaGetLastError();
    parent<<<1, 32>>>(out, codes, mode);
    const int launch = cudaGetLastError(), sync = cudaDeviceSynchronize(), after = cudaGetLastError();
    int h[64], c[8]; cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost); cudaMemcpy(c, codes, sizeof c, cudaMemcpyDeviceToHost);
    printf("mode %d: host launch %d sync %d last %d; device peek %d last %d launch %d peek %d last %d again %d; buffer %d align %d\n",
           mode, launch, sync, after, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    printf("mode %d out:", mode); for (int i = 0; i < 64; ++i) printf(" %d", h[i]); printf("\n");
  }
  // a host error before the launch is not the device's
  cudaMemcpy(nullptr, nullptr, 4, cudaMemcpyHostToDevice);
  const int host_error = cudaPeekAtLastError();
  cudaMemset(codes, 0xff, 8 * sizeof(int));
  parent<<<1, 32>>>(out, codes, 0);
  const int launch = cudaGetLastError(), sync = cudaDeviceSynchronize();
  int c[8]; cudaMemcpy(c, codes, sizeof c, cudaMemcpyDeviceToHost);
  printf("host error first: host error %d host launch %d sync %d; device peek %d last %d launch %d\n", host_error, launch, sync, c[0], c[1], c[2]);
}
