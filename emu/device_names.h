// SPDX-License-Identifier: Apache-2.0
/* CUDA's questions about the device and about a kernel, by their own names, with the answers of a GB10. The types and the profile are those of gb10_device.h. Opt-in, outside API 1.
 * How many registers a kernel has only nvcc knows: the occupancy is that of a kernel with few of them, and numRegs is 0. */
#ifndef CUDA_EMU_DEVICE_NAMES_H
#define CUDA_EMU_DEVICE_NAMES_H
#include <algorithm>
#include <map>
#include <mutex>

#include "cuda_runtime.h"
#include "gb10_device.h"
#include "last_error.h"

enum cudaComputeMode { cudaComputeModeDefault = 0, cudaComputeModeExclusive = 1, cudaComputeModeProhibited = 2, cudaComputeModeExclusiveProcess = 3 };
enum cudaFlushGPUDirectRDMAWritesOptions { cudaFlushGPUDirectRDMAWritesOptionHost = 1, cudaFlushGPUDirectRDMAWritesOptionMemOps = 2 };
enum cudaGPUDirectRDMAWritesOrdering { cudaGPUDirectRDMAWritesOrderingNone = 0, cudaGPUDirectRDMAWritesOrderingOwner = 100, cudaGPUDirectRDMAWritesOrderingAllDevices = 200 };
enum cudaDeviceNumaConfig { cudaDeviceNumaConfigNone = 0, cudaDeviceNumaConfigNumaNode };

/* Header-only, as before the installed library had these names: a program that includes this header gets these, by the names below. */
#define cudaDeviceGetAttribute cuda_emu_names_device_attribute
#define cudaGetDeviceProperties cuda_emu_names_device_properties
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) { return emu::rt::record_error(cudaError_t(emu::gb10::get_attribute(value, attribute, device))); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* to, int device) { return emu::rt::record_error(cudaError_t(emu::gb10::get_properties(to, device))); }

struct cudaFuncAttributes {
  size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
  int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion, cacheModeCA, maxDynamicSharedSizeBytes, preferredShmemCarveout;
};

namespace emu::occupancy {
constexpr int kProcessors = 48, kWarps = 48, kBlocks = 24, kMostShared = 101376;
constexpr size_t kMemory = 102400;  // what the blocks of one processor share

/* How much shared memory the blocks of a kernel may ask for: 49,152 bytes until cudaFuncSetAttribute() says more, or less. */
inline int most_shared(const void* kernel, const int* set = nullptr) {
  static std::mutex mutex;
  static std::map<const void*, int> most;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto at = most.try_emplace(kernel, 49152).first;
  if (set) at->second = *set;
  return at->second;
}
inline int warps(int threads) { return (threads + 31) / 32; }
inline int active(const void* kernel, int threads, size_t bytes) {
  if (threads < 1 || threads > 1024 || bytes > size_t(std::max(most_shared(kernel), 49152))) return 0;
  return std::min({kBlocks, kWarps / warps(threads), int(kMemory / (bytes + 1024))});
}
/* The size of a block, up to `limit`, with which most threads run at once, and the largest of those that are as good. */
template <class Bytes>
void potential(const void* kernel, Bytes bytes_of, int limit, int* block, int* grid) {
  int best = 0;
  *block = *grid = 0;
  for (int threads = limit == 0 || limit > 1024 ? 1024 : limit; threads > 0; threads = threads % 32 ? threads / 32 * 32 : threads - 32) {
    const int blocks = active(kernel, threads, bytes_of(threads));
    if (blocks * threads > best) best = blocks * threads, *block = threads, *grid = blocks * kProcessors;
  }
}
}  // namespace emu::occupancy

template <class F>
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* to, F* kernel) {
  if (!to) return emu::rt::record_error(cudaErrorInvalidValue);
  *to = {0, 0, 0, 1024, 0, 121, 121, 0, emu::occupancy::most_shared(reinterpret_cast<const void*>(kernel)), -1};
  return cudaSuccess;
}
namespace emu {
void non_portable_clusters(const void* kernel, bool allowed);  // cluster.h
}
template <class F>
cudaError_t cudaFuncSetAttribute(F* kernel, cudaFuncAttribute attribute, int value) {
  /* On a GB10 (GPU gates 2327, 2355 and 2576) every value is taken: a value other than 0 allows clusters of more than 8 blocks, 0 refuses them again. */
  if (attribute == cudaFuncAttributeNonPortableClusterSizeAllowed) {
    emu::non_portable_clusters(reinterpret_cast<const void*>(kernel), value != 0);
    (void)emu::rt::take_last_error();  // as for the shared memory size below
    return cudaSuccess;
  }
  if (attribute != cudaFuncAttributeMaxDynamicSharedMemorySize || value < 0 || value > emu::occupancy::kMostShared) return emu::rt::record_error(cudaErrorInvalidValue);
  emu::occupancy::most_shared(reinterpret_cast<const void*>(kernel), &value);
  emu::rt::take_last_error();  // on a GB10 cudaGetLastError() then has forgotten an earlier error
  return cudaSuccess;
}
template <class... P>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, void (*kernel)(P...), int threads, size_t bytes) {
  if (!blocks || threads < 1) return emu::rt::record_error(cudaErrorInvalidValue);
  *blocks = emu::occupancy::active(reinterpret_cast<const void*>(kernel), threads, bytes);
  return cudaSuccess;
}
/* On a GB10 cudaGetLastError() does not hear of the errors of these two. */
template <class F>
cudaError_t cudaOccupancyMaxPotentialBlockSize(int* grid, int* block, F* kernel, size_t bytes = 0, int limit = 0) {
  if (!grid || !block) return cudaErrorInvalidValue;
  emu::occupancy::potential(reinterpret_cast<const void*>(kernel), [bytes](int) { return bytes; }, limit, block, grid);
  return cudaSuccess;
}
template <class Bytes, class F>
cudaError_t cudaOccupancyMaxPotentialBlockSizeVariableSMem(int* grid, int* block, F* kernel, Bytes bytes_of, int limit = 0) {
  if (!grid || !block) return cudaErrorInvalidValue;
  emu::occupancy::potential(reinterpret_cast<const void*>(kernel), [&](int threads) { return size_t(bytes_of(dim3(threads))); }, limit, block, grid);
  return cudaSuccess;
}
/* What each block can have if so many of them are to run at once on one processor */
template <class... P>
cudaError_t cudaOccupancyAvailableDynamicSMemPerBlock(size_t* bytes, void (*kernel)(P...), int blocks, int threads) {
  using namespace emu::occupancy;
  if (!bytes || blocks < 1 || threads < 1 || blocks > kBlocks || threads > 1024 || blocks * warps(threads) > kWarps) return emu::rt::record_error(cudaErrorInvalidValue);
  *bytes = std::min(size_t(most_shared(reinterpret_cast<const void*>(kernel))), kMemory / blocks / 128 * 128);
  return cudaSuccess;
}
#endif
