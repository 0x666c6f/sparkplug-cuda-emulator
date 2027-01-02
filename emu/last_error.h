// SPDX-License-Identifier: Apache-2.0
// CUDA's two questions about the last error: of this host thread, and in a kernel of the GPU thread (cuda_device_runtime_api.h). The installed
// library has them by CUDA's names (emu/last_error.cpp); this header stays for the files that include it.
#ifndef CUDA_EMU_LAST_ERROR_H
#define CUDA_EMU_LAST_ERROR_H
#include "runtime_state.h"
#include "include/cuda_device_runtime_api.h"  // the device-side launch, not emu/cuda_device_runtime_api.h of the device error text
#include "include/cuda_runtime_api.h"
#endif
