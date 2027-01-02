// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

extern "C" CUresult CUDAAPI __real_cuGetErrorName(CUresult, const char**);
extern "C" CUresult CUDAAPI __real_cuGetErrorString(CUresult, const char**);

extern "C" CUresult CUDAAPI __wrap_cuGetErrorName(CUresult error, const char** out) {
  const char* mutation = std::getenv("DRIVER_ERROR_LOOKUP_MUTATION");
  if (mutation && std::strcmp(mutation, "preserve-invalid-name") == 0 &&
      static_cast<int>(error) == 9) return CUDA_ERROR_INVALID_VALUE;
  return __real_cuGetErrorName(error, out);
}

extern "C" CUresult CUDAAPI __wrap_cuGetErrorString(CUresult error, const char** out) {
  const char* mutation = std::getenv("DRIVER_ERROR_LOOKUP_MUTATION");
  if (mutation && std::strcmp(mutation, "alias-destroyed-context") == 0 &&
      error == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
    return __real_cuGetErrorString(CUDA_ERROR_INVALID_CONTEXT, out);
  }
  return __real_cuGetErrorString(error, out);
}
