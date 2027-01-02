// The parts that the emulator stops at: 12 blocks with each disallowing value. nvcc -std=c++17 -arch=sm_121a gpuonly.cu
#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <initializer_list>
__global__ void wide() {}
int main() {
  for (int value : {0, 1, 2, -1, 12, INT_MAX, INT_MIN}) {
    const int e = int(cudaFuncSetAttribute(wide, cudaFuncAttributeNonPortableClusterSizeAllowed, value));
    const int l = int(cudaGetLastError());
    cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeClusterDimension; attr.val.clusterDim.x = 12; attr.val.clusterDim.y = 1; attr.val.clusterDim.z = 1;
    const cudaLaunchConfig_t cfg{dim3(12), dim3(32), 0, nullptr, &attr, 1};
    const int le = int(cudaLaunchKernelEx(&cfg, wide));
    const int s = int(cudaDeviceSynchronize());
    const int ll = int(cudaGetLastError());
    printf("set %d: error %d, last %d, launch 12: error %d, sync %d, last %d\n", value, e, l, le, s, ll);
  }
  return 0;
}
