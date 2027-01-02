// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
#include <type_traits>
#define ABI_ALIGNOF(T) alignof(T)
static_assert(std::is_same_v<decltype(CUgraphNodeParams::kernel), CUDA_KERNEL_NODE_PARAMS_v3>);
#else
#define ABI_ALIGNOF(T) _Alignof(T)
_Static_assert(_Generic(((CUgraphNodeParams*)0)->kernel,
                       CUDA_KERNEL_NODE_PARAMS_v3: 1, default: 0), "kernel member type");
#endif

#define OFFSET(T, member) printf(#member " %zu\n", offsetof(T, member))

int main(void) {
  printf("node %zu %zu\n", sizeof(CUgraphNodeParams), ABI_ALIGNOF(CUgraphNodeParams));
  OFFSET(CUgraphNodeParams, type);
  OFFSET(CUgraphNodeParams, reserved0);
  OFFSET(CUgraphNodeParams, kernel);
  OFFSET(CUgraphNodeParams, memcpy);
  OFFSET(CUgraphNodeParams, reserved2);
  printf("kernel %zu %zu\n", sizeof(CUDA_KERNEL_NODE_PARAMS_v3),
         ABI_ALIGNOF(CUDA_KERNEL_NODE_PARAMS_v3));
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, func);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, gridDimX);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, gridDimY);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, gridDimZ);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, blockDimX);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, blockDimY);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, blockDimZ);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, sharedMemBytes);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, kernelParams);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, extra);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, kern);
  OFFSET(CUDA_KERNEL_NODE_PARAMS_v3, ctx);

  CUgraphNodeParams node;
  memset(&node, 0, sizeof(node));
  node.type = CU_GRAPH_NODE_TYPE_KERNEL;
  node.kernel.gridDimX = 0x12345678;
  node.kernel.gridDimY = 2;
  node.kernel.gridDimZ = 3;
  node.kernel.blockDimX = 4;
  node.kernel.blockDimY = 5;
  node.kernel.blockDimZ = 6;
  node.kernel.sharedMemBytes = 0x280;
  const unsigned char* bytes = (const unsigned char*)&node;
  for (size_t i = 0; i < sizeof(node); ++i) {
    if (bytes[i] != 0) printf("byte %zu %02x\n", i, (unsigned)bytes[i]);
  }
  return 0;
}
