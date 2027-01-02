// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using CreateV2 = CUresult (CUDAAPI *)(CUcontext*, unsigned int, CUdevice);
static CreateV2 original;

static CUresult CUDAAPI wrong_legacy_error(CUcontext* out, unsigned int flags, CUdevice device) {
  const CUresult result = original(out, flags, device);
  return result == CUDA_ERROR_OUT_OF_MEMORY ? CUDA_ERROR_INVALID_VALUE : result;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("CTX_CREATE_MUTATION");
  if (mutation && std::strcmp(symbol, "cuCtxCreate") == 0) {
    if (version >= 11040 && version < 12050 && std::strcmp(mutation, "modern-abi") == 0) {
      version = 12050;
    } else if (version >= 2000 && version < 3020 && std::strcmp(mutation, "legacy-error") == 0) {
      const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
      if (*function) {
        original = reinterpret_cast<CreateV2>(*function);
        *function = reinterpret_cast<void*>(&wrong_legacy_error);
      }
      return status;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
