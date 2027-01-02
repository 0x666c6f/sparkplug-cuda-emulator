// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using Upload = CUresult (CUDAAPI *)(CUgraphExec, CUstream);
static Upload original;

static CUresult CUDAAPI suppress_capture_status(CUgraphExec exec, CUstream stream) {
  const CUresult result = original(exec, stream);
  return result == CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED ? CUDA_SUCCESS : result;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_UPLOAD_MUTATION");
  if (mutation && std::strcmp(symbol, "cuGraphUpload") == 0) {
    if (std::strcmp(mutation, "legacy-default") == 0) {
      flags = CU_GET_PROC_ADDRESS_LEGACY_STREAM;
    } else if (std::strcmp(mutation, "suppress-capture-status") == 0 &&
               flags != CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
      const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
      if (*function) {
        original = reinterpret_cast<Upload>(*function);
        *function = reinterpret_cast<void*>(&suppress_capture_status);
      }
      return status;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
