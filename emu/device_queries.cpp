// SPDX-License-Identifier: Apache-2.0
// cudaDeviceGetAttribute and cudaGetDeviceProperties by CUDA's names, with the answers of a GB10 (emu/gb10_device.h, tests/device_queries).
#include "include/cuda_runtime_api.h"
#include "gb10_device.h"
#include "runtime_state.h"

extern "C" cudaError_t CUDARTAPI cudaDeviceGetAttribute(int* value, enum cudaDeviceAttr attr, int device) {
  return emu::rt::record_error(cudaError_t(emu::gb10::get_attribute(value, attr, device)));
}
extern "C" cudaError_t CUDARTAPI cudaGetDeviceProperties(struct cudaDeviceProp* prop, int device) {
  return emu::rt::record_error(cudaError_t(emu::gb10::get_properties(prop, device)));
}
