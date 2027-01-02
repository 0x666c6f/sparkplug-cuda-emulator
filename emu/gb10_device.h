// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 device query types and a single GB10 profile. See tests/device_queries.
#pragma once

#include <stddef.h>
#include <string.h>

#ifndef CU_UUID_HAS_BEEN_DEFINED
#define CU_UUID_HAS_BEEN_DEFINED
struct CUuuid_st { char bytes[16]; };
using CUuuid = CUuuid_st;
#endif
using cudaUUID_t = CUuuid_st;

#ifndef CUDA_EMU_DEVICE_QUERY_TYPES  // the installed driver_types.h has them
enum cudaDeviceAttr {
  cudaDevAttrMaxThreadsPerBlock = 1,
  cudaDevAttrMaxBlockDimX = 2,
  cudaDevAttrMaxBlockDimY = 3,
  cudaDevAttrMaxBlockDimZ = 4,
  cudaDevAttrMaxGridDimX = 5,
  cudaDevAttrMaxGridDimY = 6,
  cudaDevAttrMaxGridDimZ = 7,
  cudaDevAttrMaxSharedMemoryPerBlock = 8,
  cudaDevAttrTotalConstantMemory = 9,
  cudaDevAttrWarpSize = 10,
  cudaDevAttrMaxPitch = 11,
  cudaDevAttrMaxRegistersPerBlock = 12,
  cudaDevAttrClockRate = 13,
  cudaDevAttrTextureAlignment = 14,
  cudaDevAttrGpuOverlap = 15,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrKernelExecTimeout = 17,
  cudaDevAttrIntegrated = 18,
  cudaDevAttrCanMapHostMemory = 19,
  cudaDevAttrComputeMode = 20,
  cudaDevAttrMaxTexture1DWidth = 21,
  cudaDevAttrMaxTexture2DWidth = 22,
  cudaDevAttrMaxTexture2DHeight = 23,
  cudaDevAttrMaxTexture3DWidth = 24,
  cudaDevAttrMaxTexture3DHeight = 25,
  cudaDevAttrMaxTexture3DDepth = 26,
  cudaDevAttrMaxTexture2DLayeredWidth = 27,
  cudaDevAttrMaxTexture2DLayeredHeight = 28,
  cudaDevAttrMaxTexture2DLayeredLayers = 29,
  cudaDevAttrSurfaceAlignment = 30,
  cudaDevAttrConcurrentKernels = 31,
  cudaDevAttrEccEnabled = 32,
  cudaDevAttrPciBusId = 33,
  cudaDevAttrPciDeviceId = 34,
  cudaDevAttrTccDriver = 35,
  cudaDevAttrMemoryClockRate = 36,
  cudaDevAttrGlobalMemoryBusWidth = 37,
  cudaDevAttrL2CacheSize = 38,
  cudaDevAttrMaxThreadsPerMultiProcessor = 39,
  cudaDevAttrAsyncEngineCount = 40,
  cudaDevAttrUnifiedAddressing = 41,
  cudaDevAttrMaxTexture1DLayeredWidth = 42,
  cudaDevAttrMaxTexture1DLayeredLayers = 43,
  cudaDevAttrMaxTexture2DGatherWidth = 45,
  cudaDevAttrMaxTexture2DGatherHeight = 46,
  cudaDevAttrMaxTexture3DWidthAlt = 47,
  cudaDevAttrMaxTexture3DHeightAlt = 48,
  cudaDevAttrMaxTexture3DDepthAlt = 49,
  cudaDevAttrPciDomainId = 50,
  cudaDevAttrTexturePitchAlignment = 51,
  cudaDevAttrMaxTextureCubemapWidth = 52,
  cudaDevAttrMaxTextureCubemapLayeredWidth = 53,
  cudaDevAttrMaxTextureCubemapLayeredLayers = 54,
  cudaDevAttrMaxSurface1DWidth = 55,
  cudaDevAttrMaxSurface2DWidth = 56,
  cudaDevAttrMaxSurface2DHeight = 57,
  cudaDevAttrMaxSurface3DWidth = 58,
  cudaDevAttrMaxSurface3DHeight = 59,
  cudaDevAttrMaxSurface3DDepth = 60,
  cudaDevAttrMaxSurface1DLayeredWidth = 61,
  cudaDevAttrMaxSurface1DLayeredLayers = 62,
  cudaDevAttrMaxSurface2DLayeredWidth = 63,
  cudaDevAttrMaxSurface2DLayeredHeight = 64,
  cudaDevAttrMaxSurface2DLayeredLayers = 65,
  cudaDevAttrMaxSurfaceCubemapWidth = 66,
  cudaDevAttrMaxSurfaceCubemapLayeredWidth = 67,
  cudaDevAttrMaxSurfaceCubemapLayeredLayers = 68,
  cudaDevAttrMaxTexture1DLinearWidth = 69,
  cudaDevAttrMaxTexture2DLinearWidth = 70,
  cudaDevAttrMaxTexture2DLinearHeight = 71,
  cudaDevAttrMaxTexture2DLinearPitch = 72,
  cudaDevAttrMaxTexture2DMipmappedWidth = 73,
  cudaDevAttrMaxTexture2DMipmappedHeight = 74,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrMaxTexture1DMipmappedWidth = 77,
  cudaDevAttrStreamPrioritiesSupported = 78,
  cudaDevAttrGlobalL1CacheSupported = 79,
  cudaDevAttrLocalL1CacheSupported = 80,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
  cudaDevAttrMaxRegistersPerMultiprocessor = 82,
  cudaDevAttrManagedMemory = 83,
  cudaDevAttrIsMultiGpuBoard = 84,
  cudaDevAttrMultiGpuBoardGroupID = 85,
  cudaDevAttrHostNativeAtomicSupported = 86,
  cudaDevAttrSingleToDoublePrecisionPerfRatio = 87,
  cudaDevAttrPageableMemoryAccess = 88,
  cudaDevAttrConcurrentManagedAccess = 89,
  cudaDevAttrComputePreemptionSupported = 90,
  cudaDevAttrCanUseHostPointerForRegisteredMem = 91,
  cudaDevAttrReserved92 = 92,
  cudaDevAttrReserved93 = 93,
  cudaDevAttrReserved94 = 94,
  cudaDevAttrCooperativeLaunch = 95,
  cudaDevAttrReserved96 = 96,
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrCanFlushRemoteWrites = 98,
  cudaDevAttrHostRegisterSupported = 99,
  cudaDevAttrPageableMemoryAccessUsesHostPageTables = 100,
  cudaDevAttrDirectManagedMemAccessFromHost = 101,
  cudaDevAttrMaxBlocksPerMultiprocessor = 106,
  cudaDevAttrMaxPersistingL2CacheSize = 108,
  cudaDevAttrMaxAccessPolicyWindowSize = 109,
  cudaDevAttrReservedSharedMemoryPerBlock = 111,
  cudaDevAttrSparseCudaArraySupported = 112,
  cudaDevAttrHostRegisterReadOnlySupported = 113,
  cudaDevAttrTimelineSemaphoreInteropSupported = 114,
  cudaDevAttrMemoryPoolsSupported = 115,
  cudaDevAttrGPUDirectRDMASupported = 116,
  cudaDevAttrGPUDirectRDMAFlushWritesOptions = 117,
  cudaDevAttrGPUDirectRDMAWritesOrdering = 118,
  cudaDevAttrMemoryPoolSupportedHandleTypes = 119,
  cudaDevAttrClusterLaunch = 120,
  cudaDevAttrDeferredMappingCudaArraySupported = 121,
  cudaDevAttrReserved122 = 122,
  cudaDevAttrReserved123 = 123,
  cudaDevAttrReserved124 = 124,
  cudaDevAttrIpcEventSupport = 125,
  cudaDevAttrMemSyncDomainCount = 126,
  cudaDevAttrReserved127 = 127,
  cudaDevAttrReserved128 = 128,
  cudaDevAttrReserved129 = 129,
  cudaDevAttrNumaConfig = 130,
  cudaDevAttrNumaId = 131,
  cudaDevAttrReserved132 = 132,
  cudaDevAttrMpsEnabled = 133,
  cudaDevAttrHostNumaId = 134,
  cudaDevAttrD3D12CigSupported = 135,
  cudaDevAttrVulkanCigSupported = 138,
  cudaDevAttrGpuPciDeviceId = 139,
  cudaDevAttrGpuPciSubsystemId = 140,
  cudaDevAttrReserved141 = 141,
  cudaDevAttrHostNumaMemoryPoolsSupported = 142,
  cudaDevAttrHostNumaMultinodeIpcSupported = 143,
  cudaDevAttrHostMemoryPoolsSupported = 144,
  cudaDevAttrReserved145 = 145,
  cudaDevAttrOnlyPartialHostNativeAtomicSupported = 147,
  cudaDevAttrAtomicReductionSupported = 148,
  cudaDevAttrLocalityDomainCount = 149,
  cudaDevAttrOversizedSharedMemoryPerBlock = 150,
  cudaDevAttrCigStreamsSupported = 151,
  cudaDevAttrLocalityDomainMultiprocessorCount = 157,
  cudaDevAttrTensorMapLargeTensorMinSize = 160,
  cudaDevAttrMax = 161,
};

struct cudaDeviceProp {
  char name[256];
  cudaUUID_t uuid;
  char luid[8];
  unsigned int luidDeviceNodeMask;
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  size_t memPitch;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int multiProcessorCount;
  int integrated;
  int canMapHostMemory;
  int maxTexture1D;
  int maxTexture1DMipmap;
  int maxTexture2D[2];
  int maxTexture2DMipmap[2];
  int maxTexture2DLinear[3];
  int maxTexture2DGather[2];
  int maxTexture3D[3];
  int maxTexture3DAlt[3];
  int maxTextureCubemap;
  int maxTexture1DLayered[2];
  int maxTexture2DLayered[3];
  int maxTextureCubemapLayered[2];
  int maxSurface1D;
  int maxSurface2D[2];
  int maxSurface3D[3];
  int maxSurface1DLayered[2];
  int maxSurface2DLayered[3];
  int maxSurfaceCubemap;
  int maxSurfaceCubemapLayered[2];
  size_t surfaceAlignment;
  int concurrentKernels;
  int ECCEnabled;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  int tccDriver;
  int asyncEngineCount;
  int unifiedAddressing;
  int memoryBusWidth;
  int l2CacheSize;
  int persistingL2CacheMaxSize;
  int maxThreadsPerMultiProcessor;
  int streamPrioritiesSupported;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int managedMemory;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int hostNativeAtomicSupported;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int computePreemptionSupported;
  int canUseHostPointerForRegisteredMem;
  int cooperativeLaunch;
  size_t sharedMemPerBlockOptin;
  int pageableMemoryAccessUsesHostPageTables;
  int directManagedMemAccessFromHost;
  int maxBlocksPerMultiProcessor;
  int accessPolicyMaxWindowSize;
  size_t reservedSharedMemPerBlock;
  int hostRegisterSupported;
  int sparseCudaArraySupported;
  int hostRegisterReadOnlySupported;
  int timelineSemaphoreInteropSupported;
  int memoryPoolsSupported;
  int gpuDirectRDMASupported;
  unsigned int gpuDirectRDMAFlushWritesOptions;
  int gpuDirectRDMAWritesOrdering;
  unsigned int memoryPoolSupportedHandleTypes;
  int deferredMappingCudaArraySupported;
  int ipcEventSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  int deviceNumaConfig;
  int deviceNumaId;
  int mpsEnabled;
  int hostNumaId;
  unsigned int gpuPciDeviceID;
  unsigned int gpuPciSubsystemID;
  int hostNumaMultinodeIpcSupported;
  int reserved[56];
};
#endif

namespace emu::gb10 {

// The observed driver accepts the whole interval [1,147], including unnamed
// slots. Some later IDs have names in the toolkit but fail on this driver.
inline constexpr int attributes[] = {
  /*   0 */ 0, 1024, 1024, 1024, 64, 2147483647, 65535, 65535,
  /*   8 */ 49152, 65536, 32, 2147483647, 65536, 2418000, 512, 1,
  /*  16 */ 48, 1, 1, 1, 0, 131072, 131072, 65536,
  /*  24 */ 16384, 16384, 16384, 32768, 32768, 2048, 512, 1,
  /*  32 */ 0, 1, 0, 0, 8533000, 256, 25165824, 1536,
  /*  40 */ 1, 1, 32768, 2048, 1, 32768, 32768, 8192,
  /*  48 */ 8192, 32768, 15, 32, 32768, 32768, 2046, 32768,
  /*  56 */ 131072, 65536, 16384, 16384, 16384, 32768, 2048, 32768,
  /*  64 */ 32768, 2048, 32768, 32768, 2046, 268435456, 131072, 65000,
  /*  72 */ 2097120, 32768, 32768, 12, 1, 32768, 1, 1,
  /*  80 */ 1, 102400, 65536, 1, 0, 0, 1, 64,
  /*  88 */ 1, 1, 1, 1, 0, 0, 0, 1,
  /*  96 */ 1, 101376, 0, 1, 1, 0, 1, 1,
  /* 104 */ 0, 0, 24, 1, 18874368, 134217728, 0, 1024,
  /* 112 */ 1, 0, 1, 1, 0, 1, 100, 1,
  /* 120 */ 1, 1, 1, 1, 0, 1, 4, 1,
  /* 128 */ 0, 1, 0, -1, 0, 0, 0, 0,
  /* 136 */ 0, 0, 0, 772935902, 4318, 1, 1, 0,
  /* 144 */ 1, 1, 1, 0,
};

inline constexpr cudaDeviceProp profile = [] {
  cudaDeviceProp p{};
  constexpr char name[] = "NVIDIA GB10";
  for (size_t i = 0; i < sizeof(name); ++i) p.name[i] = name[i];
  p.uuid = {"EMU-GB10-000001"};  // Stable virtual identity, independent of the physical unit.
  p.totalGlobalMem = 130594021376;
  p.sharedMemPerBlock = attributes[cudaDevAttrMaxSharedMemoryPerBlock];
  p.regsPerBlock = attributes[cudaDevAttrMaxRegistersPerBlock];
  p.warpSize = attributes[cudaDevAttrWarpSize];
  p.memPitch = attributes[cudaDevAttrMaxPitch];
  p.maxThreadsPerBlock = attributes[cudaDevAttrMaxThreadsPerBlock];
  p.maxThreadsDim[0] = attributes[cudaDevAttrMaxBlockDimX];
  p.maxThreadsDim[1] = attributes[cudaDevAttrMaxBlockDimY];
  p.maxThreadsDim[2] = attributes[cudaDevAttrMaxBlockDimZ];
  p.maxGridSize[0] = attributes[cudaDevAttrMaxGridDimX];
  p.maxGridSize[1] = attributes[cudaDevAttrMaxGridDimY];
  p.maxGridSize[2] = attributes[cudaDevAttrMaxGridDimZ];
  p.totalConstMem = attributes[cudaDevAttrTotalConstantMemory];
  p.major = attributes[cudaDevAttrComputeCapabilityMajor];
  p.minor = attributes[cudaDevAttrComputeCapabilityMinor];
  p.textureAlignment = attributes[cudaDevAttrTextureAlignment];
  p.texturePitchAlignment = attributes[cudaDevAttrTexturePitchAlignment];
  p.multiProcessorCount = attributes[cudaDevAttrMultiProcessorCount];
  p.integrated = attributes[cudaDevAttrIntegrated];
  p.canMapHostMemory = attributes[cudaDevAttrCanMapHostMemory];
  p.maxTexture1D = attributes[cudaDevAttrMaxTexture1DWidth];
  p.maxTexture1DMipmap = attributes[cudaDevAttrMaxTexture1DMipmappedWidth];
  p.maxTexture2D[0] = attributes[cudaDevAttrMaxTexture2DWidth];
  p.maxTexture2D[1] = attributes[cudaDevAttrMaxTexture2DHeight];
  p.maxTexture2DMipmap[0] = attributes[cudaDevAttrMaxTexture2DMipmappedWidth];
  p.maxTexture2DMipmap[1] = attributes[cudaDevAttrMaxTexture2DMipmappedHeight];
  p.maxTexture2DLinear[0] = attributes[cudaDevAttrMaxTexture2DLinearWidth];
  p.maxTexture2DLinear[1] = attributes[cudaDevAttrMaxTexture2DLinearHeight];
  p.maxTexture2DLinear[2] = attributes[cudaDevAttrMaxTexture2DLinearPitch];
  p.maxTexture2DGather[0] = attributes[cudaDevAttrMaxTexture2DGatherWidth];
  p.maxTexture2DGather[1] = attributes[cudaDevAttrMaxTexture2DGatherHeight];
  p.maxTexture3D[0] = attributes[cudaDevAttrMaxTexture3DWidth];
  p.maxTexture3D[1] = attributes[cudaDevAttrMaxTexture3DHeight];
  p.maxTexture3D[2] = attributes[cudaDevAttrMaxTexture3DDepth];
  p.maxTexture3DAlt[0] = attributes[cudaDevAttrMaxTexture3DWidthAlt];
  p.maxTexture3DAlt[1] = attributes[cudaDevAttrMaxTexture3DHeightAlt];
  p.maxTexture3DAlt[2] = attributes[cudaDevAttrMaxTexture3DDepthAlt];
  p.maxTextureCubemap = attributes[cudaDevAttrMaxTextureCubemapWidth];
  p.maxTexture1DLayered[0] = attributes[cudaDevAttrMaxTexture1DLayeredWidth];
  p.maxTexture1DLayered[1] = attributes[cudaDevAttrMaxTexture1DLayeredLayers];
  p.maxTexture2DLayered[0] = attributes[cudaDevAttrMaxTexture2DLayeredWidth];
  p.maxTexture2DLayered[1] = attributes[cudaDevAttrMaxTexture2DLayeredHeight];
  p.maxTexture2DLayered[2] = attributes[cudaDevAttrMaxTexture2DLayeredLayers];
  p.maxTextureCubemapLayered[0] = attributes[cudaDevAttrMaxTextureCubemapLayeredWidth];
  p.maxTextureCubemapLayered[1] = attributes[cudaDevAttrMaxTextureCubemapLayeredLayers];
  p.maxSurface1D = attributes[cudaDevAttrMaxSurface1DWidth];
  p.maxSurface2D[0] = attributes[cudaDevAttrMaxSurface2DWidth];
  p.maxSurface2D[1] = attributes[cudaDevAttrMaxSurface2DHeight];
  p.maxSurface3D[0] = attributes[cudaDevAttrMaxSurface3DWidth];
  p.maxSurface3D[1] = attributes[cudaDevAttrMaxSurface3DHeight];
  p.maxSurface3D[2] = attributes[cudaDevAttrMaxSurface3DDepth];
  p.maxSurface1DLayered[0] = attributes[cudaDevAttrMaxSurface1DLayeredWidth];
  p.maxSurface1DLayered[1] = attributes[cudaDevAttrMaxSurface1DLayeredLayers];
  p.maxSurface2DLayered[0] = attributes[cudaDevAttrMaxSurface2DLayeredWidth];
  p.maxSurface2DLayered[1] = attributes[cudaDevAttrMaxSurface2DLayeredHeight];
  p.maxSurface2DLayered[2] = attributes[cudaDevAttrMaxSurface2DLayeredLayers];
  p.maxSurfaceCubemap = attributes[cudaDevAttrMaxSurfaceCubemapWidth];
  p.maxSurfaceCubemapLayered[0] = attributes[cudaDevAttrMaxSurfaceCubemapLayeredWidth];
  p.maxSurfaceCubemapLayered[1] = attributes[cudaDevAttrMaxSurfaceCubemapLayeredLayers];
  p.surfaceAlignment = attributes[cudaDevAttrSurfaceAlignment];
  p.concurrentKernels = attributes[cudaDevAttrConcurrentKernels];
  p.ECCEnabled = attributes[cudaDevAttrEccEnabled];
  p.pciBusID = attributes[cudaDevAttrPciBusId];
  p.pciDeviceID = attributes[cudaDevAttrPciDeviceId];
  p.pciDomainID = attributes[cudaDevAttrPciDomainId];
  p.tccDriver = attributes[cudaDevAttrTccDriver];
  p.asyncEngineCount = attributes[cudaDevAttrAsyncEngineCount];
  p.unifiedAddressing = attributes[cudaDevAttrUnifiedAddressing];
  p.memoryBusWidth = attributes[cudaDevAttrGlobalMemoryBusWidth];
  p.l2CacheSize = attributes[cudaDevAttrL2CacheSize];
  p.persistingL2CacheMaxSize = attributes[cudaDevAttrMaxPersistingL2CacheSize];
  p.maxThreadsPerMultiProcessor = attributes[cudaDevAttrMaxThreadsPerMultiProcessor];
  p.streamPrioritiesSupported = attributes[cudaDevAttrStreamPrioritiesSupported];
  p.globalL1CacheSupported = attributes[cudaDevAttrGlobalL1CacheSupported];
  p.localL1CacheSupported = attributes[cudaDevAttrLocalL1CacheSupported];
  p.sharedMemPerMultiprocessor = attributes[cudaDevAttrMaxSharedMemoryPerMultiprocessor];
  p.regsPerMultiprocessor = attributes[cudaDevAttrMaxRegistersPerMultiprocessor];
  p.managedMemory = attributes[cudaDevAttrManagedMemory];
  p.isMultiGpuBoard = attributes[cudaDevAttrIsMultiGpuBoard];
  p.multiGpuBoardGroupID = attributes[cudaDevAttrMultiGpuBoardGroupID];
  p.hostNativeAtomicSupported = attributes[cudaDevAttrHostNativeAtomicSupported];
  p.pageableMemoryAccess = attributes[cudaDevAttrPageableMemoryAccess];
  p.concurrentManagedAccess = attributes[cudaDevAttrConcurrentManagedAccess];
  p.computePreemptionSupported = attributes[cudaDevAttrComputePreemptionSupported];
  p.canUseHostPointerForRegisteredMem = attributes[cudaDevAttrCanUseHostPointerForRegisteredMem];
  p.cooperativeLaunch = attributes[cudaDevAttrCooperativeLaunch];
  p.sharedMemPerBlockOptin = attributes[cudaDevAttrMaxSharedMemoryPerBlockOptin];
  p.pageableMemoryAccessUsesHostPageTables = attributes[cudaDevAttrPageableMemoryAccessUsesHostPageTables];
  p.directManagedMemAccessFromHost = attributes[cudaDevAttrDirectManagedMemAccessFromHost];
  p.maxBlocksPerMultiProcessor = attributes[cudaDevAttrMaxBlocksPerMultiprocessor];
  p.accessPolicyMaxWindowSize = attributes[cudaDevAttrMaxAccessPolicyWindowSize];
  p.reservedSharedMemPerBlock = attributes[cudaDevAttrReservedSharedMemoryPerBlock];
  p.hostRegisterSupported = attributes[cudaDevAttrHostRegisterSupported];
  p.sparseCudaArraySupported = attributes[cudaDevAttrSparseCudaArraySupported];
  p.hostRegisterReadOnlySupported = attributes[cudaDevAttrHostRegisterReadOnlySupported];
  p.timelineSemaphoreInteropSupported = attributes[cudaDevAttrTimelineSemaphoreInteropSupported];
  p.memoryPoolsSupported = attributes[cudaDevAttrMemoryPoolsSupported];
  p.gpuDirectRDMASupported = attributes[cudaDevAttrGPUDirectRDMASupported];
  p.gpuDirectRDMAFlushWritesOptions = attributes[cudaDevAttrGPUDirectRDMAFlushWritesOptions];
  p.gpuDirectRDMAWritesOrdering = attributes[cudaDevAttrGPUDirectRDMAWritesOrdering];
  p.memoryPoolSupportedHandleTypes = attributes[cudaDevAttrMemoryPoolSupportedHandleTypes];
  p.deferredMappingCudaArraySupported = attributes[cudaDevAttrDeferredMappingCudaArraySupported];
  p.ipcEventSupported = attributes[cudaDevAttrIpcEventSupport];
  p.clusterLaunch = attributes[cudaDevAttrClusterLaunch];
  p.unifiedFunctionPointers = 1;
  p.deviceNumaConfig = attributes[cudaDevAttrNumaConfig];
  p.deviceNumaId = attributes[cudaDevAttrNumaId];
  p.mpsEnabled = attributes[cudaDevAttrMpsEnabled];
  p.hostNumaId = attributes[cudaDevAttrHostNumaId];
  p.gpuPciDeviceID = attributes[cudaDevAttrGpuPciDeviceId];
  p.gpuPciSubsystemID = attributes[cudaDevAttrGpuPciSubsystemId];
  p.hostNumaMultinodeIpcSupported = attributes[cudaDevAttrHostNumaMultinodeIpcSupported];
  return p;
}();

// Profile queries are stateless. The runtime owns error propagation.
enum class QueryStatus { success = 0, invalid_value = 1, invalid_device = 101 };

inline QueryStatus get_properties(cudaDeviceProp *out, int device) {
  if (!out) return QueryStatus::invalid_value;
  if (device != 0) return QueryStatus::invalid_device;
  // CUDA writes the prefix including padding but leaves reserved[] alone.
  memcpy(out, &profile, offsetof(cudaDeviceProp, reserved));
  return QueryStatus::success;
}

inline QueryStatus get_attribute(int *out, cudaDeviceAttr attr, int device) {
  if (!out) return QueryStatus::invalid_value;
  if (device != 0) return QueryStatus::invalid_device;
  const auto id = static_cast<unsigned>(attr);
  if (!id || id >= sizeof(attributes) / sizeof(*attributes)) return QueryStatus::invalid_value;
  *out = attributes[id];
  return QueryStatus::success;
}

}  // namespace emu::gb10
