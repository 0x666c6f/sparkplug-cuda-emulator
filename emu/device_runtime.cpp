// SPDX-License-Identifier: Apache-2.0
/* The device-side launch of cuda_device_runtime_api.h, as far as the emulator can go: it checks a launch as a GB10 does (GPU gate 2345) and keeps the error
 * of each GPU thread for its cudaGetLastError and cudaPeekAtLastError. A child grid cannot run while its parent runs here (emu::launching()), so a launch
 * that a GB10 would run fails closed with cudaErrorNotSupported. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"
#include "cuda_device_runtime_api.h"

#include <map>
#include <memory>
#include <stdint.h>
#include <stdio.h>
#include <utility>
#include <vector>

namespace {

/* One host thread runs the threads of a grid one at a time; a GPU thread is its block and its number in it, in the grid that runs now. */
struct Errors {
  uint64_t launch = ~0ull;
  std::map<std::pair<std::pair<unsigned, unsigned>, std::pair<unsigned, uint32_t>>, cudaError_t> of;
  std::vector<std::unique_ptr<unsigned char[]>> buffers;  // the parameter buffers of this grid, until the next one
};
thread_local Errors errors;

Errors& now() {
  if (errors.launch != emu::launch_count()) {
    errors.of.clear();
    errors.buffers.clear();
    errors.launch = emu::launch_count();
  }
  return errors;
}

cudaError_t& error_of_this_thread() {
  const uint32_t lane = emu::B.cur ? emu::thread_number(*emu::B.cur) : 0;
  return now().of[{{emu::B.idx.x, emu::B.idx.y}, {emu::B.idx.z, lane}}];
}

cudaError_t fail(cudaError_t e) {
  if (emu::launching()) error_of_this_thread() = e;
  return e;
}

}  // namespace

extern "C" cudaError_t CUDARTAPI cuda_emu_device_error(int take) {
  if (!emu::launching()) return cudaSuccess;
  cudaError_t& e = error_of_this_thread();
  const cudaError_t was = e;
  if (take) e = cudaSuccess;
  return was;
}

extern "C" void* CUDARTAPI cudaGetParameterBuffer(size_t alignment, size_t size) {
  if (!emu::launching()) return nullptr;  // device code only
  const size_t align = alignment > 64 ? alignment : 64;  // a GB10 gives 64-byte aligned buffers
  auto& list = now().buffers;
  list.emplace_back(new unsigned char[size + align]());
  auto address = reinterpret_cast<uintptr_t>(list.back().get());
  return reinterpret_cast<void*>((address + align - 1) / align * align);
}

extern "C" cudaError_t CUDARTAPI cudaLaunchDevice(void* func, void* parameterBuffer, dim3 grid, dim3 block, unsigned int sharedMemSize,
                                                  cudaStream_t stream) {
  (void)sharedMemSize;
  if (!emu::launching()) return cudaErrorNotSupported;  // device code only
  if (!func || !parameterBuffer) return fail(cudaErrorInvalidValue);
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z || emu::too_large(block)) return fail(cudaErrorInvalidConfiguration);
  if (stream) return fail(cudaErrorInvalidValue);  // a GB10 refuses the tail-launch and fire-and-forget streams outside a device graph too
  static bool told = false;
  if (!told) {
    told = true;
    fprintf(stderr, "cuda-emulator: cudaLaunchDevice: a child grid cannot run while its parent grid runs (cudaErrorNotSupported)\n");
  }
  return fail(cudaErrorNotSupported);
}
