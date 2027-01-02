// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

static CUresult CUDAAPI drop_host_update(CUgraphExec exec, CUgraphNode node,
                                         const CUDA_HOST_NODE_PARAMS* params) {
  CUgraphNodeType type{};
  if (params && cuGraphNodeGetType(node, &type) == CUDA_SUCCESS && type == CU_GRAPH_NODE_TYPE_HOST) {
    return CUDA_SUCCESS;
  }
  return cuGraphExecHostNodeSetParams(exec, node, params);
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_EXEC_SETTER_MUTATION");
  if (mutation && std::strcmp(symbol, "cuGraphExecHostNodeSetParams") == 0) {
    if (std::strcmp(mutation, "early-version") == 0 && version == 10010) {
      version = 10020;
    } else if (std::strcmp(mutation, "drop-host-update") == 0 && version >= 10020) {
      const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
      if (*function) {
        *function = reinterpret_cast<void*>(&drop_host_update);
      }
      return status;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
