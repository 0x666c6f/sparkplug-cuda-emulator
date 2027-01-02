/* cuda_device_runtime_api.h: the device-side launch of CUDA 13.5 (dynamic parallelism) for the CPU emulator, by CUDA's names. Lane 13.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * A kernel may ask for a parameter buffer and submit a child grid as a GB10 does (tests/device_launch_installed): a configuration that cannot run gives
 * cudaErrorInvalidConfiguration (9), and any stream but the default one cudaErrorInvalidValue (1), as the error of the calling GPU thread, which its
 * cudaGetLastError and cudaPeekAtLastError read. The emulator cannot run a child grid while its parent runs: a launch that a GB10 would run fails closed
 * with cudaErrorNotSupported and a message. A GB10 (sm_121) has no device-side cudaDeviceSynchronize. */
#ifndef CUDA_EMU_CUDA_DEVICE_RUNTIME_API_H
#define CUDA_EMU_CUDA_DEVICE_RUNTIME_API_H

#include <stddef.h>

#include "dim3.h"
#include "driver_types.h"

/* CUDA 13.5's per-grid streams of a device-side launch. */
#define cudaStreamTailLaunch ((cudaStream_t)0x3)
#define cudaStreamFireAndForget ((cudaStream_t)0x4)
#define cudaStreamGraphTailLaunch (cudaStream_t)0x0100000000000000
#define cudaStreamGraphFireAndForget (cudaStream_t)0x0200000000000000
#define cudaStreamGraphFireAndForgetAsSibling (cudaStream_t)0x0300000000000000

#ifdef __cplusplus
extern "C" {
#endif
void* CUDARTAPI cudaGetParameterBuffer(size_t alignment, size_t size);
cudaError_t CUDARTAPI cudaLaunchDevice(void* func, void* parameterBuffer, dim3 gridDimension, dim3 blockDimension, unsigned int sharedMemSize,
                                       cudaStream_t stream);
/* The error of the calling GPU thread, for the cudaGetLastError and cudaPeekAtLastError of a kernel (emu/last_error.h). */
cudaError_t CUDARTAPI cuda_emu_device_error(int take);
#ifdef __cplusplus
}
#endif

#endif
