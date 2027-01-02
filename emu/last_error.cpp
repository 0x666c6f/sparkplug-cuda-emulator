// SPDX-License-Identifier: Apache-2.0
// cudaGetLastError and cudaPeekAtLastError by CUDA's names: of this host thread, and in a kernel of the GPU thread (emu/device_runtime.cpp).
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "include/cuda_device_runtime_api.h"  // the device-side launch, not emu/cuda_device_runtime_api.h of the device error text
#include "runtime_state.h"

extern "C" cudaError_t CUDARTAPI cudaGetLastError(void) { return emu::launching() ? cuda_emu_device_error(1) : emu::rt::take_last_error(); }
extern "C" cudaError_t CUDARTAPI cudaPeekAtLastError(void) { return emu::launching() ? cuda_emu_device_error(0) : emu::rt::peek_last_error(); }
