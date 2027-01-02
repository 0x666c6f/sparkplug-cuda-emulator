// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("STREAM_METADATA_MUTATION");
  if (mutation && flags == CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
    if (std::strcmp(mutation, "early-flags") == 0 &&
        std::strcmp(symbol, "cuStreamGetFlags") == 0 && version == 6999) {
      version = 7000;
    } else if (std::strcmp(mutation, "legacy-ids") == 0 &&
               std::strcmp(symbol, "cuStreamGetId") == 0) {
      flags = CU_GET_PROC_ADDRESS_LEGACY_STREAM;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
