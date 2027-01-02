// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using Get = CUresult (CUDAAPI *)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS_v1*);
static Get original;

static CUresult CUDAAPI clobber_failed_get(CUgraphNode node, CUDA_KERNEL_NODE_PARAMS_v1* params) {
  const auto status = original(node, params);
  if (params && status != CUDA_SUCCESS) *params = {};
  return status;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_KERNEL_LOOKUP_MUTATION");
  if (mutation && version >= 10000 && version < 12000 &&
      std::strcmp(symbol, "cuGraphKernelNodeGetParams") == 0) {
    if (std::strcmp(mutation, "wide-abi") == 0) {
      return __real_cuGetProcAddress_v2(symbol, function, 12000, flags, detail);
    }
    const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
    if (*function && std::strcmp(mutation, "clobber-error") == 0) {
      original = reinterpret_cast<Get>(*function);
      *function = reinterpret_cast<void*>(&clobber_failed_get);
    }
    return status;
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
