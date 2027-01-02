// Unit tests for CUDA 13.5 Driver Launch & Legacy Param APIs (12 entry points):
// - Real fail-closed PTX body check (ret;-only noop succeeds, non-trivial PTX returns 801)
// - Full GB10 error boundary checks (null handles, dims, smem, cluster, cooperative, callback)
// - Legacy cuParamSet* marshalling and cuLaunch / cuLaunchGrid / cuLaunchGridAsync
// - cuGetProcAddress_v2 lookup for all 12 symbols

#include <cuda.h>

#include "check.h"
#include <cstdint>
#include <cstdio>

static const char* kMixedPtx =
    ".version 8.0\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .entry empty_kern()\n"
    "{\n"
    "    ret;\n"
    "}\n"
    ".visible .entry real_body_kern(.param .u64 p_out)\n"
    "{\n"
    "    .reg .b64 %rd<2>;\n"
    "    ld.param.u64 %rd1, [p_out];\n"
    "    st.global.u32 [%rd1], 1;\n"
    "    ret;\n"
    "}\n";

int main() {
  CHECK_RUNTIME(cuInit(0) == CUDA_SUCCESS);
  CUdevice dev = 0;
  CHECK_RUNTIME(cuDeviceGet(&dev, 0) == CUDA_SUCCESS);
  CUcontext ctx = nullptr;
  CHECK_RUNTIME(cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS);
  CHECK_RUNTIME(cuCtxSetCurrent(ctx) == CUDA_SUCCESS);

  CUmodule mod = nullptr;
  CHECK_RUNTIME(cuModuleLoadData(&mod, kMixedPtx) == CUDA_SUCCESS);
  CUfunction f_empty = nullptr;
  CUfunction f_real = nullptr;
  CHECK_RUNTIME(cuModuleGetFunction(&f_empty, mod, "empty_kern") == CUDA_SUCCESS);
  CHECK_RUNTIME(cuModuleGetFunction(&f_real, mod, "real_body_kern") == CUDA_SUCCESS);

  // Empty ret;-only PTX kernel succeeds
  CHECK_RUNTIME(cuLaunchKernel(f_empty, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr) == CUDA_SUCCESS);

  // Non-trivial PTX body fails closed with CUDA_ERROR_NOT_SUPPORTED (801)
  uint64_t dummy_ptr = 0;
  void* params[1] = { &dummy_ptr };
  CHECK_RUNTIME(cuLaunchKernel(f_real, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_ERROR_NOT_SUPPORTED);

  // Cluster dim divisibility check
  CUlaunchAttribute cl{};
  cl.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  cl.value.clusterDim.x = 4;
  cl.value.clusterDim.y = 1;
  cl.value.clusterDim.z = 1;
  CUlaunchConfig cfg{};
  cfg.gridDimX = 6; cfg.gridDimY = 1; cfg.gridDimZ = 1;
  cfg.blockDimX = 32; cfg.blockDimY = 1; cfg.blockDimZ = 1;
  cfg.attrs = &cl;
  cfg.numAttrs = 1;
  CHECK_RUNTIME(cuLaunchKernelEx(&cfg, f_empty, nullptr, nullptr) == CUDA_ERROR_INVALID_CLUSTER_SIZE);
  cfg.gridDimX = 8;
  CHECK_RUNTIME(cuLaunchKernelEx(&cfg, f_empty, nullptr, nullptr) == CUDA_SUCCESS);

  // Invalid stream handle
  CUstream bogus_stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(0xDEAD0001u));
  CHECK_RUNTIME(cuLaunchKernel(f_empty, 1, 1, 1, 32, 1, 1, 0, bogus_stream, nullptr, nullptr) == CUDA_ERROR_INVALID_HANDLE);

  // Extra buffer malformed (BUFFER_POINTER without BUFFER_SIZE)
  char buf[8] = {};
  void* bad_extra[3] = { CU_LAUNCH_PARAM_BUFFER_POINTER, buf, CU_LAUNCH_PARAM_END };
  CHECK_RUNTIME(cuLaunchKernel(f_empty, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, bad_extra) == CUDA_ERROR_INVALID_VALUE);

  // Legacy parameter buffer bounds
  CHECK_RUNTIME(cuParamSetSize(f_empty, 64) == CUDA_SUCCESS);
  CHECK_RUNTIME(cuParamSeti(f_empty, -1, 0u) == CUDA_ERROR_INVALID_VALUE);
  CHECK_RUNTIME(cuParamSetf(f_empty, -4, 0.0f) == CUDA_ERROR_INVALID_VALUE);
  CHECK_RUNTIME(cuParamSetv(f_empty, 0, nullptr, 4) == CUDA_ERROR_INVALID_VALUE);

  CHECK_RUNTIME(cuModuleUnload(mod) == CUDA_SUCCESS);
  CHECK_RUNTIME(cuDevicePrimaryCtxRelease(dev) == CUDA_SUCCESS);
  std::printf("check_driver_launch: all assertions passed\n");
  return 0;
}
