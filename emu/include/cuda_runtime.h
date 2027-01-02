/* cuda_runtime.h — in place of the toolkit's, which a machine without CUDA does not have:
 * API 1 qualifiers, vector/launch types, the host runtime core (cuda_runtime_api.h),
 * and CUDA's C++ typed allocation wrappers. */
#ifndef CUDA_EMU_CUDA_RUNTIME_H
#define CUDA_EMU_CUDA_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#include "cuda_core_types.h"

/* cuda_builtins.h makes macros of these two names, and the structures here have members with them. */
#pragma push_macro("gridDim")
#pragma push_macro("blockDim")
#undef gridDim
#undef blockDim

#include "cuda_runtime_api.h"
#include "cuda_device_runtime_api.h"

#ifdef __cplusplus
// Host entry points used by compiler-generated launch stubs.
extern "C" unsigned CUDARTAPI __cudaPushCallConfiguration(
    dim3 grid, dim3 block = 1, size_t shared = 0, CUstream_st* stream = nullptr);
extern "C" cudaError_t CUDARTAPI __cudaPopCallConfiguration(
    dim3* grid, dim3* block, size_t* shared, void* stream);

static inline cudaError_t cudaEventCreate(cudaEvent_t* event, unsigned int flags) {
  return ::cudaEventCreateWithFlags(event, flags);
}

static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                               cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
  (void)pErrorNode;
  (void)pLogBuffer;
  (void)bufferSize;
  return ::cudaGraphInstantiate(pGraphExec, graph, 0);
}

static inline cudaError_t cudaMallocHost(void** ptr, size_t size, unsigned int flags) {
  return ::cudaHostAlloc(ptr, size, flags);
}

template <class T>
static inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
  return ::cudaMalloc((void**)(void*)devPtr, size);
}

template <class T>
static inline cudaError_t cudaMallocHost(T** ptr, size_t size, unsigned int flags = 0) {
  return cudaMallocHost((void**)(void*)ptr, size, flags);
}

template <class T>
static inline cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags) {
  return ::cudaHostAlloc((void**)(void*)ptr, size, flags);
}

template <class T>
static inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags) {
  return ::cudaHostGetDevicePointer((void**)(void*)pDevice, pHost, flags);
}

template <class T>
static inline cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal) {
  return ::cudaMallocManaged((void**)(void*)devPtr, size, flags);
}

template <typename T>
static inline cudaError_t cudaMemPrefetchBatchAsync(T** dptrs, size_t* sizes, size_t count,
                                                    struct cudaMemLocation* prefetchLocs, size_t* prefetchLocIdxs,
                                                    size_t numPrefetchLocs, unsigned long long flags,
                                                    cudaStream_t stream) {
  return ::cudaMemPrefetchBatchAsync((void**)dptrs, sizes, count, prefetchLocs, prefetchLocIdxs, numPrefetchLocs, flags,
                                     stream);
}

template <typename T>
static inline cudaError_t cudaMemPrefetchBatchAsync(T** dptrs, size_t* sizes, size_t count,
                                                    struct cudaMemLocation prefetchLocs, unsigned long long flags,
                                                    cudaStream_t stream) {
  size_t prefetchLocIdxs = 0;
  return ::cudaMemPrefetchBatchAsync((void**)dptrs, sizes, count, &prefetchLocs, &prefetchLocIdxs, 1, flags, stream);
}

template <typename T>
static inline cudaError_t cudaMemDiscardAndPrefetchBatchAsync(T** dptrs, size_t* sizes, size_t count,
                                                              struct cudaMemLocation* prefetchLocs,
                                                              size_t* prefetchLocIdxs, size_t numPrefetchLocs,
                                                              unsigned long long flags, cudaStream_t stream) {
  return ::cudaMemDiscardAndPrefetchBatchAsync((void**)dptrs, sizes, count, prefetchLocs, prefetchLocIdxs,
                                               numPrefetchLocs, flags, stream);
}

template <typename T>
static inline cudaError_t cudaMemDiscardAndPrefetchBatchAsync(T** dptrs, size_t* sizes, size_t count,
                                                              struct cudaMemLocation prefetchLocs,
                                                              unsigned long long flags, cudaStream_t stream) {
  size_t prefetchLocIdxs = 0;
  return ::cudaMemDiscardAndPrefetchBatchAsync((void**)dptrs, sizes, count, &prefetchLocs, &prefetchLocIdxs, 1, flags,
                                               stream);
}

template <class T>
static inline cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream, T* devPtr, size_t length = 0,
                                                   unsigned int flags = cudaMemAttachSingle) {
  return ::cudaStreamAttachMemAsync(stream, (void*)devPtr, length, flags);
}

template <class T>
static inline cudaError_t cudaMallocPitch(T** devPtr, size_t* pitch, size_t width, size_t height) {
  return ::cudaMallocPitch((void**)(void*)devPtr, pitch, width, height);
}

static inline cudaError_t cudaMallocAsync(void** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return ::cudaMallocFromPoolAsync(ptr, size, memPool, stream);
}

template <class T>
static inline cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaStream_t stream) {
  return ::cudaMallocAsync((void**)(void*)ptr, size, stream);
}

template <class T>
static inline cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return ::cudaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

template <class T>
static inline cudaError_t cudaMallocFromPoolAsync(T** ptr, size_t size, cudaMemPool_t memPool, cudaStream_t stream) {
  return ::cudaMallocFromPoolAsync((void**)(void*)ptr, size, memPool, stream);
}

template <typename T, typename U>
static inline cudaError_t cudaMemcpyBatchAsync(T* const* dsts, U* const* srcs, const size_t* sizes, size_t count,
                                               struct cudaMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                               cudaStream_t hStream) {
  return ::cudaMemcpyBatchAsync((void* const*)dsts, (const void* const*)srcs, sizes, count, attrs, attrsIdxs, numAttrs,
                                hStream);
}

template <typename T, typename U>
static inline cudaError_t cudaMemcpyBatchAsync(T* const* dsts, U* const* srcs, const size_t* sizes, size_t count,
                                               struct cudaMemcpyAttributes attr, cudaStream_t hStream) {
  size_t attrsIdxs = 0;
  return ::cudaMemcpyBatchAsync((void* const*)dsts, (const void* const*)srcs, sizes, count, &attr, &attrsIdxs, 1,
                                hStream);
}

template <typename T, typename U>
static inline cudaError_t cudaMemcpyAsync(T dst, U src, const size_t size, struct cudaMemcpyAttributes* attr,
                                          cudaStream_t hStream) {
  return ::cudaMemcpyWithAttributesAsync((void*)dst, (const void*)src, size, attr, hStream);
}

template <class T>
static inline cudaError_t cudaGetSymbolAddress(void** devPtr, const T& symbol) {
  return ::cudaGetSymbolAddress(devPtr, (const void*)&symbol);
}

template <class T>
static inline cudaError_t cudaGetSymbolSize(size_t* size, const T& symbol) {
  if (!size) return ::cudaGetSymbolSize(size, (const void*)&symbol);
  *size = sizeof(T);
  return cudaSuccess;
}

template <class T>
static inline cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                             enum cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyToSymbol(static_cast<const void*>(&symbol), nullptr, 1u, 0u, kind);
  }
  return ::cudaMemcpyToSymbol(static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                                  enum cudaMemcpyKind kind = cudaMemcpyHostToDevice, cudaStream_t stream = 0) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyToSymbolAsync(static_cast<const void*>(&symbol), nullptr, 1u, 0u, kind, stream);
  }
  return ::cudaMemcpyToSymbolAsync(static_cast<const void*>(&symbol), src, count, offset, kind, stream);
}

template <class T>
static inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                               enum cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyFromSymbol(nullptr, static_cast<const void*>(&symbol), 1u, 0u, kind);
  }
  return ::cudaMemcpyFromSymbol(dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                                    enum cudaMemcpyKind kind = cudaMemcpyDeviceToHost, cudaStream_t stream = 0) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaMemcpyFromSymbolAsync(nullptr, static_cast<const void*>(&symbol), 1u, 0u, kind, stream);
  }
  return ::cudaMemcpyFromSymbolAsync(dst, static_cast<const void*>(&symbol), count, offset, kind, stream);
}

template <class T>
static inline cudaError_t cudaGraphAddMemcpyNodeToSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                         const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                         const T& symbol, const void* src, size_t count, size_t offset,
                                                         enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphAddMemcpyNodeToSymbol(pGraphNode, graph, pDependencies, numDependencies, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphAddMemcpyNodeToSymbol(pGraphNode, graph, pDependencies, numDependencies, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphAddMemcpyNodeFromSymbol(cudaGraphNode_t* pGraphNode, cudaGraph_t graph,
                                                           const cudaGraphNode_t* pDependencies, size_t numDependencies,
                                                           void* dst, const T& symbol, size_t count, size_t offset,
                                                           enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphAddMemcpyNodeFromSymbol(pGraphNode, graph, pDependencies, numDependencies, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphAddMemcpyNodeFromSymbol(pGraphNode, graph, pDependencies, numDependencies, dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphMemcpyNodeSetParamsToSymbol(cudaGraphNode_t node, const T& symbol, const void* src,
                                                               size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphMemcpyNodeSetParamsToSymbol(node, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphMemcpyNodeSetParamsToSymbol(node, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphMemcpyNodeSetParamsFromSymbol(cudaGraphNode_t node, void* dst, const T& symbol,
                                                                 size_t count, size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphMemcpyNodeSetParamsFromSymbol(node, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphMemcpyNodeSetParamsFromSymbol(node, dst, static_cast<const void*>(&symbol), count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphExecMemcpyNodeSetParamsToSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                                   const T& symbol, const void* src, size_t count,
                                                                   size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, static_cast<const void*>(nullptr), src, count, offset, kind);
  }
  return ::cudaGraphExecMemcpyNodeSetParamsToSymbol(hGraphExec, node, static_cast<const void*>(&symbol), src, count, offset, kind);
}

template <class T>
static inline cudaError_t cudaGraphExecMemcpyNodeSetParamsFromSymbol(cudaGraphExec_t hGraphExec, cudaGraphNode_t node,
                                                                     void* dst, const T& symbol, size_t count,
                                                                     size_t offset, enum cudaMemcpyKind kind) {
  if (offset > sizeof(T) || count > sizeof(T) - offset) {
    return ::cudaGraphExecMemcpyNodeSetParamsFromSymbol(hGraphExec, node, dst, static_cast<const void*>(nullptr), count, offset, kind);
  }
  return ::cudaGraphExecMemcpyNodeSetParamsFromSymbol(hGraphExec, node, dst, static_cast<const void*>(&symbol), count, offset, kind);
}

static inline cudaError_t CUDARTAPI cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                                        cudaGraphNode_t* hErrorNode_out,
                                                        enum cudaGraphExecUpdateResult* updateResult_out) {
  cudaGraphExecUpdateResultInfo resultInfo;
  cudaError_t status = ::cudaGraphExecUpdate(hGraphExec, hGraph, &resultInfo);
  if (hErrorNode_out) *hErrorNode_out = resultInfo.errorNode;
  if (updateResult_out) *updateResult_out = resultInfo.result;
  return status;
}

template <class T>
static inline cudaError_t cudaUserObjectCreate(cudaUserObject_t* object_out, T* objectToWrap,
                                               unsigned int initialRefcount, unsigned int flags) {
  return ::cudaUserObjectCreate(
      object_out, objectToWrap, [](void* vpObj) { delete reinterpret_cast<T*>(vpObj); }, initialRefcount, flags);
}

template <class T>
static inline cudaError_t cudaUserObjectCreate(cudaUserObject_t* object_out, T* objectToWrap,
                                               unsigned int initialRefcount, cudaUserObjectFlags flags) {
  return cudaUserObjectCreate(object_out, objectToWrap, initialRefcount, static_cast<unsigned int>(flags));
}

template <class T>
static inline cudaError_t cudaGetKernel(cudaKernel_t* kernelPtr, T* func) {
  return ::cudaGetKernel(kernelPtr, (const void*)func);
}

template <class T>
static inline cudaError_t cudaLibraryGetGlobal(T** dptr, size_t* bytes, cudaLibrary_t library, const char* name) {
  return ::cudaLibraryGetGlobal((void**)(void*)dptr, bytes, library, name);
}

template <class T>
static inline cudaError_t cudaLibraryGetManaged(T** dptr, size_t* bytes, cudaLibrary_t library, const char* name) {
  return ::cudaLibraryGetManaged((void**)(void*)dptr, bytes, library, name);
}

template <class T>
static inline cudaError_t cudaLibraryGetUnifiedFunction(T** fptr, cudaLibrary_t library, const char* symbol) {
  return ::cudaLibraryGetUnifiedFunction((void**)(void*)fptr, library, symbol);
}
/* CUDA's C++ forms of the occupancy queries, for a kernel by its own type. emu/device_names.h, opt-in, has more special forms, which win where it
 * is included. */
template <class T>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, T* func, int blockSize, size_t dynamicSMemSize) {
  return ::cudaOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, (const void*)func, blockSize, dynamicSMemSize);
}
template <class T>
static inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, T* func, int blockSize, size_t dynamicSMemSize,
                                                                                unsigned int flags) {
  return ::cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, (const void*)func, blockSize, dynamicSMemSize, flags);
}
template <class T>
static inline cudaError_t cudaOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, T* func, int numBlocks, int blockSize) {
  return ::cudaOccupancyAvailableDynamicSMemPerBlock(dynamicSmemSize, (const void*)func, numBlocks, blockSize);
}

#endif

#pragma pop_macro("blockDim")
#pragma pop_macro("gridDim")

// Arrays, texture objects and the functions that read them (texture_types.h, texture_indirect_functions.h).
#ifdef CUDA_EMU_ENABLE_TEXTURES
#include "channel_descriptor.h"
#include "texture_indirect_functions.h"
#endif

#endif
