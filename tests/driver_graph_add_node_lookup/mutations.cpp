// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_ADD_LOOKUP_MUTATION");
  if (mutation && std::strcmp(symbol, "cuGraphAddNode") == 0) {
    if (std::strcmp(mutation, "alias-old-to-new") == 0 && version >= 12020 && version < 12030) {
      version = 12030;
    }
    if (std::strcmp(mutation, "accept-early-version") == 0 && version == 12010) version = 12020;
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
