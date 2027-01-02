// SPDX-License-Identifier: Apache-2.0
// Exercise the GB10 profile independently of the host runtime.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#if defined(__CUDACC__) || defined(CUDA_EMU_INSTALLED_RUNTIME)  // nvcc, or the installed emulator by CUDA's names (tests/runtime_query_exports_installed)
#include <cuda_runtime.h>
static constexpr auto query_properties = &cudaGetDeviceProperties;
static constexpr auto query_attribute = &cudaDeviceGetAttribute;
#else
#include "gb10_device.h"
static constexpr auto query_properties = &emu::gb10::get_properties;
static constexpr auto query_attribute = &emu::gb10::get_attribute;
#endif

static void attribute(int id, int device, bool null = false) {
  int value = -1234567;
  auto result = query_attribute(null ? nullptr : &value, static_cast<cudaDeviceAttr>(id), device);
  std::printf("attr %d %d %d %d %d\n", id, device, int(null), value, int(result));
}

template<class T>
static void print_value(T v) {
  std::printf(" %lld", static_cast<long long>(v));
}

template<class T, size_t N>
static void print_value(const T (&v)[N]) {
  for (auto element : v) print_value(element);
}

static void properties(const cudaDeviceProp &p) {
  std::printf("layout %zu %zu\n", sizeof(p), alignof(cudaDeviceProp));
  std::printf("name %.256s\n", p.name);
  // A UUID identifies one physical unit. Check its shape and stability only.
  std::printf("uuid %zu %zu\n", offsetof(cudaDeviceProp, uuid), sizeof(p.uuid.bytes));
#define FIELD(key) do { \
  std::printf(#key " %zu %zu", offsetof(cudaDeviceProp, key), sizeof(p.key)); \
  print_value(p.key); \
  std::putchar('\n'); \
} while (false)
  FIELD(luid);
  FIELD(luidDeviceNodeMask);
  FIELD(totalGlobalMem);
  FIELD(sharedMemPerBlock);
  FIELD(regsPerBlock);
  FIELD(warpSize);
  FIELD(memPitch);
  FIELD(maxThreadsPerBlock);
  FIELD(maxThreadsDim);
  FIELD(maxGridSize);
  FIELD(totalConstMem);
  FIELD(major);
  FIELD(minor);
  FIELD(textureAlignment);
  FIELD(texturePitchAlignment);
  FIELD(multiProcessorCount);
  FIELD(integrated);
  FIELD(canMapHostMemory);
  FIELD(maxTexture1D);
  FIELD(maxTexture1DMipmap);
  FIELD(maxTexture2D);
  FIELD(maxTexture2DMipmap);
  FIELD(maxTexture2DLinear);
  FIELD(maxTexture2DGather);
  FIELD(maxTexture3D);
  FIELD(maxTexture3DAlt);
  FIELD(maxTextureCubemap);
  FIELD(maxTexture1DLayered);
  FIELD(maxTexture2DLayered);
  FIELD(maxTextureCubemapLayered);
  FIELD(maxSurface1D);
  FIELD(maxSurface2D);
  FIELD(maxSurface3D);
  FIELD(maxSurface1DLayered);
  FIELD(maxSurface2DLayered);
  FIELD(maxSurfaceCubemap);
  FIELD(maxSurfaceCubemapLayered);
  FIELD(surfaceAlignment);
  FIELD(concurrentKernels);
  FIELD(ECCEnabled);
  FIELD(pciBusID);
  FIELD(pciDeviceID);
  FIELD(pciDomainID);
  FIELD(tccDriver);
  FIELD(asyncEngineCount);
  FIELD(unifiedAddressing);
  FIELD(memoryBusWidth);
  FIELD(l2CacheSize);
  FIELD(persistingL2CacheMaxSize);
  FIELD(maxThreadsPerMultiProcessor);
  FIELD(streamPrioritiesSupported);
  FIELD(globalL1CacheSupported);
  FIELD(localL1CacheSupported);
  FIELD(sharedMemPerMultiprocessor);
  FIELD(regsPerMultiprocessor);
  FIELD(managedMemory);
  FIELD(isMultiGpuBoard);
  FIELD(multiGpuBoardGroupID);
  FIELD(hostNativeAtomicSupported);
  FIELD(pageableMemoryAccess);
  FIELD(concurrentManagedAccess);
  FIELD(computePreemptionSupported);
  FIELD(canUseHostPointerForRegisteredMem);
  FIELD(cooperativeLaunch);
  FIELD(sharedMemPerBlockOptin);
  FIELD(pageableMemoryAccessUsesHostPageTables);
  FIELD(directManagedMemAccessFromHost);
  FIELD(maxBlocksPerMultiProcessor);
  FIELD(accessPolicyMaxWindowSize);
  FIELD(reservedSharedMemPerBlock);
  FIELD(hostRegisterSupported);
  FIELD(sparseCudaArraySupported);
  FIELD(hostRegisterReadOnlySupported);
  FIELD(timelineSemaphoreInteropSupported);
  FIELD(memoryPoolsSupported);
  FIELD(gpuDirectRDMASupported);
  FIELD(gpuDirectRDMAFlushWritesOptions);
  FIELD(gpuDirectRDMAWritesOrdering);
  FIELD(memoryPoolSupportedHandleTypes);
  FIELD(deferredMappingCudaArraySupported);
  FIELD(ipcEventSupported);
  FIELD(clusterLaunch);
  FIELD(unifiedFunctionPointers);
  FIELD(deviceNumaConfig);
  FIELD(deviceNumaId);
  FIELD(mpsEnabled);
  FIELD(hostNumaId);
  FIELD(gpuPciDeviceID);
  FIELD(gpuPciSubsystemID);
  FIELD(hostNumaMultinodeIpcSupported);
  FIELD(reserved);
#undef FIELD
}

// Use each header spelling independently of the integer sweep.
static constexpr cudaDeviceAttr ids[] = {
  cudaDevAttrMaxThreadsPerBlock,
  cudaDevAttrMaxBlockDimX,
  cudaDevAttrMaxBlockDimY,
  cudaDevAttrMaxBlockDimZ,
  cudaDevAttrMaxGridDimX,
  cudaDevAttrMaxGridDimY,
  cudaDevAttrMaxGridDimZ,
  cudaDevAttrMaxSharedMemoryPerBlock,
  cudaDevAttrTotalConstantMemory,
  cudaDevAttrWarpSize,
  cudaDevAttrMaxPitch,
  cudaDevAttrMaxRegistersPerBlock,
  cudaDevAttrClockRate,
  cudaDevAttrTextureAlignment,
  cudaDevAttrGpuOverlap,
  cudaDevAttrMultiProcessorCount,
  cudaDevAttrKernelExecTimeout,
  cudaDevAttrIntegrated,
  cudaDevAttrCanMapHostMemory,
  cudaDevAttrComputeMode,
  cudaDevAttrMaxTexture1DWidth,
  cudaDevAttrMaxTexture2DWidth,
  cudaDevAttrMaxTexture2DHeight,
  cudaDevAttrMaxTexture3DWidth,
  cudaDevAttrMaxTexture3DHeight,
  cudaDevAttrMaxTexture3DDepth,
  cudaDevAttrMaxTexture2DLayeredWidth,
  cudaDevAttrMaxTexture2DLayeredHeight,
  cudaDevAttrMaxTexture2DLayeredLayers,
  cudaDevAttrSurfaceAlignment,
  cudaDevAttrConcurrentKernels,
  cudaDevAttrEccEnabled,
  cudaDevAttrPciBusId,
  cudaDevAttrPciDeviceId,
  cudaDevAttrTccDriver,
  cudaDevAttrMemoryClockRate,
  cudaDevAttrGlobalMemoryBusWidth,
  cudaDevAttrL2CacheSize,
  cudaDevAttrMaxThreadsPerMultiProcessor,
  cudaDevAttrAsyncEngineCount,
  cudaDevAttrUnifiedAddressing,
  cudaDevAttrMaxTexture1DLayeredWidth,
  cudaDevAttrMaxTexture1DLayeredLayers,
  cudaDevAttrMaxTexture2DGatherWidth,
  cudaDevAttrMaxTexture2DGatherHeight,
  cudaDevAttrMaxTexture3DWidthAlt,
  cudaDevAttrMaxTexture3DHeightAlt,
  cudaDevAttrMaxTexture3DDepthAlt,
  cudaDevAttrPciDomainId,
  cudaDevAttrTexturePitchAlignment,
  cudaDevAttrMaxTextureCubemapWidth,
  cudaDevAttrMaxTextureCubemapLayeredWidth,
  cudaDevAttrMaxTextureCubemapLayeredLayers,
  cudaDevAttrMaxSurface1DWidth,
  cudaDevAttrMaxSurface2DWidth,
  cudaDevAttrMaxSurface2DHeight,
  cudaDevAttrMaxSurface3DWidth,
  cudaDevAttrMaxSurface3DHeight,
  cudaDevAttrMaxSurface3DDepth,
  cudaDevAttrMaxSurface1DLayeredWidth,
  cudaDevAttrMaxSurface1DLayeredLayers,
  cudaDevAttrMaxSurface2DLayeredWidth,
  cudaDevAttrMaxSurface2DLayeredHeight,
  cudaDevAttrMaxSurface2DLayeredLayers,
  cudaDevAttrMaxSurfaceCubemapWidth,
  cudaDevAttrMaxSurfaceCubemapLayeredWidth,
  cudaDevAttrMaxSurfaceCubemapLayeredLayers,
  cudaDevAttrMaxTexture1DLinearWidth,
  cudaDevAttrMaxTexture2DLinearWidth,
  cudaDevAttrMaxTexture2DLinearHeight,
  cudaDevAttrMaxTexture2DLinearPitch,
  cudaDevAttrMaxTexture2DMipmappedWidth,
  cudaDevAttrMaxTexture2DMipmappedHeight,
  cudaDevAttrComputeCapabilityMajor,
  cudaDevAttrComputeCapabilityMinor,
  cudaDevAttrMaxTexture1DMipmappedWidth,
  cudaDevAttrStreamPrioritiesSupported,
  cudaDevAttrGlobalL1CacheSupported,
  cudaDevAttrLocalL1CacheSupported,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor,
  cudaDevAttrMaxRegistersPerMultiprocessor,
  cudaDevAttrManagedMemory,
  cudaDevAttrIsMultiGpuBoard,
  cudaDevAttrMultiGpuBoardGroupID,
  cudaDevAttrHostNativeAtomicSupported,
  cudaDevAttrSingleToDoublePrecisionPerfRatio,
  cudaDevAttrPageableMemoryAccess,
  cudaDevAttrConcurrentManagedAccess,
  cudaDevAttrComputePreemptionSupported,
  cudaDevAttrCanUseHostPointerForRegisteredMem,
  cudaDevAttrReserved92,
  cudaDevAttrReserved93,
  cudaDevAttrReserved94,
  cudaDevAttrCooperativeLaunch,
  cudaDevAttrReserved96,
  cudaDevAttrMaxSharedMemoryPerBlockOptin,
  cudaDevAttrCanFlushRemoteWrites,
  cudaDevAttrHostRegisterSupported,
  cudaDevAttrPageableMemoryAccessUsesHostPageTables,
  cudaDevAttrDirectManagedMemAccessFromHost,
  cudaDevAttrMaxBlocksPerMultiprocessor,
  cudaDevAttrMaxPersistingL2CacheSize,
  cudaDevAttrMaxAccessPolicyWindowSize,
  cudaDevAttrReservedSharedMemoryPerBlock,
  cudaDevAttrSparseCudaArraySupported,
  cudaDevAttrHostRegisterReadOnlySupported,
  cudaDevAttrTimelineSemaphoreInteropSupported,
  cudaDevAttrMemoryPoolsSupported,
  cudaDevAttrGPUDirectRDMASupported,
  cudaDevAttrGPUDirectRDMAFlushWritesOptions,
  cudaDevAttrGPUDirectRDMAWritesOrdering,
  cudaDevAttrMemoryPoolSupportedHandleTypes,
  cudaDevAttrClusterLaunch,
  cudaDevAttrDeferredMappingCudaArraySupported,
  cudaDevAttrReserved122,
  cudaDevAttrReserved123,
  cudaDevAttrReserved124,
  cudaDevAttrIpcEventSupport,
  cudaDevAttrMemSyncDomainCount,
  cudaDevAttrReserved127,
  cudaDevAttrReserved128,
  cudaDevAttrReserved129,
  cudaDevAttrNumaConfig,
  cudaDevAttrNumaId,
  cudaDevAttrReserved132,
  cudaDevAttrMpsEnabled,
  cudaDevAttrHostNumaId,
  cudaDevAttrD3D12CigSupported,
  cudaDevAttrVulkanCigSupported,
  cudaDevAttrGpuPciDeviceId,
  cudaDevAttrGpuPciSubsystemId,
  cudaDevAttrReserved141,
  cudaDevAttrHostNumaMemoryPoolsSupported,
  cudaDevAttrHostNumaMultinodeIpcSupported,
  cudaDevAttrHostMemoryPoolsSupported,
  cudaDevAttrReserved145,
  cudaDevAttrOnlyPartialHostNativeAtomicSupported,
  cudaDevAttrAtomicReductionSupported,
  cudaDevAttrLocalityDomainCount,
  cudaDevAttrOversizedSharedMemoryPerBlock,
  cudaDevAttrCigStreamsSupported,
  cudaDevAttrLocalityDomainMultiprocessorCount,
  cudaDevAttrTensorMapLargeTensorMinSize,
  cudaDevAttrMax,
};

int main() {
  cudaDeviceProp p{}, other{};
  std::memset(&p, 0x55, sizeof(p));
  if (int(query_properties(&p, 0)) || p.major != 12 || p.minor != 1) return 2;
  properties(p);
  cudaUUID_t empty{};
  if (int(query_properties(&other, 0)) || !std::memcmp(&p.uuid, &empty, sizeof(empty)) ||
      std::memcmp(&p, &other, offsetof(cudaDeviceProp, reserved))) return 3;
  // Include all padding and name bytes but leave out the per-unit identifier.
  p.uuid = {};
  std::printf("bytes ");
  const auto *bytes = reinterpret_cast<const unsigned char *>(&p);
  for (size_t i = 0; i < sizeof(p); ++i) std::printf("%02x", unsigned(bytes[i]));
  std::printf("\nids");
  for (auto id : ids) std::printf(" %d", int(id));
  std::putchar('\n');
  for (int id = 0; id <= 255; ++id) attribute(id, 0);
  for (int device : {-1, 1, 2147483647}) {
    unsigned char before[sizeof(other)];
    std::memcpy(before, &other, sizeof(other));
    auto result = query_properties(&other, device);
    std::printf("device %d %d %d\n", device, int(result), int(query_properties(nullptr, device)));
    if (std::memcmp(before, &other, sizeof(other))) return 4;
    attribute(cudaDevAttrWarpSize, device);
    attribute(cudaDevAttrMax, device);
    attribute(cudaDevAttrWarpSize, device, true);
  }
  attribute(cudaDevAttrWarpSize, 0, true);
  attribute(cudaDevAttrMax, 0, true);
  std::printf("null %d\n", int(query_properties(nullptr, 0)));
}
