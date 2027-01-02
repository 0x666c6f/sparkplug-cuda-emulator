/* runtime_state.h — internal runtime/driver state interface shared with Lane 13
 * (Emu Runtime Launch & Devices) and the emulator scheduler.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Intentionally includes only C headers and driver_types.h so it compiles safely
 * behind CUDA_EMU_NOINLINE and does not inject kernel race-check marks.
 */
#ifndef CUDA_EMU_RUNTIME_STATE_H
#define CUDA_EMU_RUNTIME_STATE_H

#include <stddef.h>
#include <stdint.h>

#include "driver_types.h"

#ifdef __cplusplus
namespace emu {
namespace rt {

/* Thread-local Runtime API last-error slot.
 * Lane 6 records failures from runtime API calls via record_error();
 * Lane 13 implements cudaGetLastError() -> take_last_error() and
 * cudaPeekAtLastError() -> peek_last_error(). */
cudaError_t record_error(cudaError_t err);
cudaError_t peek_last_error();
cudaError_t take_last_error();
void set_last_error(cudaError_t err);

/* Ensures the emulated GB10 device and primary context are initialized on the calling thread. */
cudaError_t ensure_initialized();
int current_device();

/* Validates a stream handle (0, cudaStreamLegacy, cudaStreamPerThread, or a live created stream).
 * Returns cudaSuccess or cudaErrorInvalidResourceHandle. */
cudaError_t validate_stream(cudaStream_t stream);

/* Shared GB10 hardware identity and CUdevice_attribute table (measured on NVIDIA GB10).
 * Lane 13's cudaDeviceGetAttribute / cudaGetDeviceProperties can query this directly. */
cudaError_t device_attribute(int device, int attr, int* value);
const char* device_name(int device);
size_t device_total_mem(int device);
const char* device_pci_bus_id(int device);

/* The refusal of a call that a GB10 does not allow beside a recording (tests/driver_capture_global_calls, gpuq job 2577):
 * with a recording in global mode on any thread, or in thread-local mode on the calling thread, it ends each of them
 * (status invalidated, their end returns cudaErrorStreamCaptureInvalidated) and returns cudaErrorStreamCaptureUnsupported.
 * Relaxed recordings and other threads' thread-local ones stay. Otherwise cudaSuccess. Call it first, before any argument
 * check, without holding runtime state; it does not record a last error (the caller does, as for its other errors). */
cudaError_t refuse_beside_capture();

/* True while the calling host thread is executing a cudaLaunchHostFunc / cudaStreamAddCallback. */
bool in_host_callback();

/* Resets all runtime/driver state (allocations, streams, events, contexts, errors). Test helper only. */
void reset_all_for_test();

}  // namespace rt
}  // namespace emu
#endif

#endif /* CUDA_EMU_RUNTIME_STATE_H */
