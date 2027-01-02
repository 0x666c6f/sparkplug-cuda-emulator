// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "runtime_state.h"
#include <cuda.h>

extern "C" cudaError_t CUDARTAPI cudaFuncGetParamInfo(
    const void* func, size_t paramIndex, size_t* paramOffset, size_t* paramSize) {
  using emu::rt::record_error;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);

  const auto kernel = static_cast<cudaKernel_t>(const_cast<void*>(func));
  CUlibrary library = nullptr;
  // Host-entry handles without library metadata have no recorded parameter layout.
  if (cuKernelGetLibrary(&library, kernel) != CUDA_SUCCESS || !library)
    return record_error(cudaErrorInvalidValue);

  // The metadata query validates the index before writing either output.
  if (cuKernelGetParamInfo(kernel, paramIndex, paramOffset, paramSize) != CUDA_SUCCESS)
    return record_error(cudaErrorInvalidValue);
  return cudaSuccess;
}

/* CUDA 13.5's runtime asks the driver for this, and the GB10 driver 580 of Spark A (CUDA 13.0, the version cudaDriverGetVersion gives here)
 * has no such call: GPU gate 1327 got cudaErrorCallRequiresNewerDriver for live kernels of a loaded library, and the count stayed as it was.
 * tests/runtime_func_get_param_count_installed. */
extern "C" cudaError_t CUDARTAPI cudaFuncGetParamCount(const void* func, size_t* paramCount) {
  using emu::rt::record_error;
  (void)func;
  (void)paramCount;
  if (emu::launching() || emu::rt::in_host_callback())
    return record_error(cudaErrorNotPermitted);
  return record_error(cudaErrorCallRequiresNewerDriver);
}
