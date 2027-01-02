// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include "block_occupancy.h"
#include "cuda_runtime_api.h"
#include "runtime_state.h"

namespace emu {

thread_local EmptyKernelOccupancyBinding* EmptyKernelOccupancyBinding::current_ = nullptr;

EmptyKernelOccupancyBinding::EmptyKernelOccupancyBinding(const void* kernel)
    : kernel_(kernel), previous_(current_) {
  current_ = this;
}

EmptyKernelOccupancyBinding::~EmptyKernelOccupancyBinding() { current_ = previous_; }

bool EmptyKernelOccupancyBinding::contains(const void* kernel) {
  for (auto* binding = current_; binding; binding = binding->previous_) {
    if (binding->kernel_ == kernel) return true;
  }
  return false;
}

}  // namespace emu

extern "C" cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  using emu::rt::record_error;
  if (!numBlocks || blockSize <= 0 || (flags & ~cudaOccupancyDisableCachingOverride))
    return record_error(cudaErrorInvalidValue);
  if (!func) return record_error(cudaErrorInvalidDeviceFunction);
  if (!emu::EmptyKernelOccupancyBinding::contains(func))
    return record_error(cudaErrorNotSupported);

  constexpr int max_threads = 1024;
  constexpr size_t dynamic_limit = 49152;
  if (blockSize > max_threads || dynamicSMemSize > dynamic_limit) {
    *numBlocks = 0;
    return cudaSuccess;
  }

  constexpr int warp = 32, warps_per_sm = 48, blocks_per_sm = 24;
  constexpr size_t shared_per_sm = 102400, reserved = 1024, allocation = 128;
  const int warps = (blockSize + warp - 1) / warp;
  const size_t shared = reserved + ((dynamicSMemSize + allocation - 1) / allocation) * allocation;
  *numBlocks = std::min({blocks_per_sm, warps_per_sm / warps, static_cast<int>(shared_per_sm / shared)});
  return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* func, int blockSize, size_t dynamicSMemSize) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      numBlocks, func, blockSize, dynamicSMemSize, cudaOccupancyDefault);
}

/* What each block may ask for if `numBlocks` blocks of `blockSize` threads are to run at once on one processor (GB10 gate 2330): the
 * processor's 102,400 bytes shared in units of 128, at most the default limit of 49,152. Refused with 1 for a count or size that cannot run. */
extern "C" cudaError_t CUDARTAPI cudaOccupancyAvailableDynamicSMemPerBlock(
    size_t* dynamicSmemSize, const void* func, int numBlocks, int blockSize) {
  using emu::rt::record_error;
  if (!func) return record_error(cudaErrorInvalidDeviceFunction);
  if (!emu::EmptyKernelOccupancyBinding::contains(func)) return record_error(cudaErrorNotSupported);
  constexpr int warp = 32, warps_per_sm = 48, blocks_per_sm = 24, max_threads = 1024;
  constexpr size_t shared_per_sm = 102400, dynamic_limit = 49152, allocation = 128;
  if (!dynamicSmemSize || numBlocks < 1 || blockSize < 1 || blockSize > max_threads || numBlocks > blocks_per_sm ||
      numBlocks * ((blockSize + warp - 1) / warp) > warps_per_sm)
    return record_error(cudaErrorInvalidValue);
  *dynamicSmemSize = std::min(dynamic_limit, shared_per_sm / size_t(numBlocks) / allocation * allocation);
  return cudaSuccess;
}
