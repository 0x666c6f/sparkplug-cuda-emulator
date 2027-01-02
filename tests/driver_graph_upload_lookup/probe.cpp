// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>

using Upload = CUresult (CUDAAPI *)(CUgraphExec, CUstream);

static Upload lookup(const char* name, int version, cuuint64_t flags) {
  void* fn = nullptr;
  CUdriverProcAddressQueryResult detail{};
  const auto status = cuGetProcAddress(name, &fn, version, flags, &detail);
  std::printf("lookup %s %d %llu %d %d %d\n", name, version,
              static_cast<unsigned long long>(flags), status, detail, fn != nullptr);
  return reinterpret_cast<Upload>(fn);
}
static void attempt(Upload upload, const char* label, CUgraphExec exec, CUstream stream) {
  const auto status = upload(exec, stream);
  std::printf("upload %s %d\n", label, status);
}

static bool capture_attempt(Upload upload, const char* label, CUgraphExec exec, CUstream stream, CUstream capture) {
  const auto begin = cuStreamBeginCapture(capture, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
  if (begin) {
    std::printf("begin %s %d\n", label, begin);
    return false;
  }
  const auto status = upload(exec, stream);
  CUgraph captured{};
  const auto end = cuStreamEndCapture(capture, &captured);
  std::printf("capture %s %d %d %d\n", label, status, end, captured != nullptr);
  return !captured || cuGraphDestroy(captured) == CUDA_SUCCESS;
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx)) return 1;
  lookup("cuGraphUpload", 11009, 0);
  lookup("cuGraphUpload", 11009, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  auto legacy = lookup("cuGraphUpload", 11010, CU_GET_PROC_ADDRESS_LEGACY_STREAM);
  auto ptsz = lookup("cuGraphUpload", 11010, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  auto standard = lookup("cuGraphUpload", 13000, 0);
  auto latest_ptsz = lookup("cuGraphUpload", 13000, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  lookup("cuGraphUpload_ptsz", 13000, 0);
  std::printf("identity %d %d %d\n", standard == legacy, ptsz != legacy, ptsz == latest_ptsz);
  if (!legacy || !ptsz) return 2;

  CUgraph graph{};
  CUgraphExec exec{};
  CUstream stream{}, other{};
  if (cuGraphCreate(&graph, 0) || cuGraphInstantiate(&exec, graph, 0) || cuStreamCreate(&stream, 0) ||
      cuStreamCreate(&other, CU_STREAM_NON_BLOCKING)) return 3;
  attempt(legacy, "legacy-default", exec, nullptr);
  attempt(ptsz, "ptsz-default", exec, nullptr);
  attempt(legacy, "explicit-per-thread", exec, CU_STREAM_PER_THREAD);
  attempt(ptsz, "explicit-legacy", exec, CU_STREAM_LEGACY);
  attempt(ptsz, "created-stream", exec, stream);
  attempt(ptsz, "null-exec", nullptr, stream);
  attempt(legacy, "null-exec", nullptr, stream);
  if (cuStreamSynchronize(stream) || cuCtxSynchronize()) return 4;
  if (!capture_attempt(legacy, "legacy-default", exec, nullptr, stream) ||
      !capture_attempt(ptsz, "ptsz-default", exec, nullptr, stream) ||
      !capture_attempt(legacy, "same-stream", exec, stream, stream) ||
      !capture_attempt(ptsz, "explicit-legacy", exec, CU_STREAM_LEGACY, stream) ||
      !capture_attempt(ptsz, "other-stream", exec, other, stream) ||
      !capture_attempt(legacy, "legacy-nonblocking", exec, nullptr, other) ||
      !capture_attempt(ptsz, "null-exec-same-stream", nullptr, stream, stream)) return 4;
  if (cuStreamDestroy(stream) || cuStreamDestroy(other) || cuGraphExecDestroy(exec) || cuGraphDestroy(graph) ||
      cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 5;
}
