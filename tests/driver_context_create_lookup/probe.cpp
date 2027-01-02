// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

using CreateV2 = CUresult (CUDAAPI *)(CUcontext*, unsigned int, CUdevice);
using CreateV3 = CUresult (CUDAAPI *)(CUcontext*, CUexecAffinityParam*, int, unsigned int, CUdevice);
using CreateV4 = CUresult (CUDAAPI *)(CUcontext*, CUctxCreateParams*, unsigned int, CUdevice);

static void* lookup(const char* symbol, int version) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(symbol, &fn, version, 0, &detail);
  std::printf("lookup %s %d %d %d %d\n", symbol, version, status, detail, fn != nullptr);
  return fn;
}
static bool report(const char* name, CUresult status, CUcontext created, CUcontext previous) {
  CUcontext top{};
  const auto query = cuCtxGetCurrent(&top);
  std::printf("create %s %d %d %d %d\n", name, status, created != nullptr, query, top == created);
  if (!created) return status != CUDA_SUCCESS;
  unsigned int flags{};
  const auto flag_status = cuCtxGetFlags(&flags);
  CUdevice device{};
  const auto device_status = cuCtxGetDevice(&device);
  const auto destroy = cuCtxDestroy(created);
  CUcontext after{};
  const auto next = cuCtxGetCurrent(&after);
  std::printf("lifetime %s %d %u %d %d %d %d %d\n", name, flag_status, flags,
              device_status, device, destroy, next, after == previous);
  return !destroy && !next;
}

int main() {
  CUdevice dev{};
  if (cuInit(0) || cuDeviceGet(&dev, 0)) return 1;
  lookup("cuCtxCreate", 1999);
  auto oldest = lookup("cuCtxCreate", 2000);
  auto first_last = lookup("cuCtxCreate", 3019);
  auto v2 = lookup("cuCtxCreate", 3020);
  auto second_last = lookup("cuCtxCreate", 11039);
  auto v3 = lookup("cuCtxCreate", 11040);
  auto third_last = lookup("cuCtxCreate", 12049);
  auto v4 = lookup("cuCtxCreate", 12050);
  auto current = lookup("cuCtxCreate", 13000);
  lookup("cuCtxCreate_v2", 13000);
  lookup("cuCtxCreate_v3", 13000);
  lookup("cuCtxCreate_v4", 13000);
  std::printf("identity %d %d %d %d %d %d %d\n", oldest == first_last, oldest != v2,
              v2 == second_last, v2 != v3, v3 == third_last, v3 != v4, v4 == current);
  if (!oldest || !v2 || !v3 || !v4 || oldest == v4 || v2 == v4 || v3 == v4 ||
      v2 == v3 || oldest == v3) return 2;

  CUcontext preexisting{};
  if (cuCtxGetCurrent(&preexisting) || preexisting) return 3;
  CUcontext primary{};
  if (cuDevicePrimaryCtxRetain(&primary, dev) || cuCtxSetCurrent(primary)) return 3;
  CUcontext created{};
  auto status = reinterpret_cast<CreateV2>(oldest)(&created, CU_CTX_SCHED_YIELD, dev);
  if (!report("oldest", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV2>(oldest)(&created, 0, dev);
  if (!report("oldest-auto", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV2>(oldest)(&created, ~0u, dev);
  if (!report("oldest-invalid-flags", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV2>(oldest)(&created, 0, -1);
  if (!report("oldest-invalid-device", status, created, primary)) return 4;
  status = reinterpret_cast<CreateV2>(oldest)(nullptr, 0, dev);
  std::printf("oldest-null-output %d\n", status);
  created = nullptr;
  status = reinterpret_cast<CreateV2>(v2)(&created, CU_CTX_SCHED_SPIN, dev);
  if (!report("v2", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV3>(v3)(&created, nullptr, 0, CU_CTX_SCHED_BLOCKING_SYNC, dev);
  if (!report("v3", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV4>(v4)(&created, nullptr, CU_CTX_SCHED_YIELD, dev);
  if (!report("v4", status, created, primary)) return 4;
  created = nullptr;
  status = reinterpret_cast<CreateV2>(v2)(&created, ~0u, dev);
  std::printf("invalid flags %d %d\n", status, created != nullptr);
  status = reinterpret_cast<CreateV3>(v3)(nullptr, nullptr, 0, 0, dev);
  std::printf("invalid output %d\n", status);
  CUcontext after{};
  const auto query = cuCtxGetCurrent(&after);
  std::printf("invalid stack %d %d\n", query, after == primary);
  if (cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 5;
}
