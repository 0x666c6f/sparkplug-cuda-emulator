#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

struct Output {
  std::uint32_t before;
  float milliseconds;
  std::uint32_t after;
};

static std::uint32_t bits(float value) {
  std::uint32_t result;
  static_assert(sizeof(value) == sizeof(result));
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

static void measure(const char* label, cudaEvent_t start, cudaEvent_t stop, bool positive = false) {
  constexpr Output initial{0x13579bdf, -123.25f, 0x2468ace0};
  Output output = initial;
  const auto status = cudaEventElapsedTime(&output.milliseconds, start, stop);
  const bool guards = output.before == initial.before && output.after == initial.after;
  if (positive) {
    const bool valid = std::isfinite(output.milliseconds) && output.milliseconds >= 0.0f;
    std::printf("%s status=%d finite_nonnegative=%d guards=%d\n", label,
                static_cast<int>(status), valid, guards);
  } else {
    std::printf("%s status=%d preserved=%d guards=%d\n", label, static_cast<int>(status),
                bits(output.milliseconds) == bits(initial.milliseconds), guards);
  }
}

int main() {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, disabled = nullptr, stop = nullptr;
  void* device = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
  check(cudaEventCreate(&start), "create timing-enabled start");
  check(cudaEventCreateWithFlags(&disabled, cudaEventDisableTiming), "create timing-disabled event");
  check(cudaEventCreate(&stop), "create timing-enabled stop");
  check(cudaMalloc(&device, 4096), "allocate device buffer");

  check(cudaEventRecord(start, stream), "record start");
  check(cudaMemsetAsync(device, 0x5a, 4096, stream), "enqueue device write");
  check(cudaEventRecord(disabled, stream), "record timing-disabled event");
  check(cudaEventRecord(stop, stream), "record stop");
  check(cudaEventSynchronize(start), "synchronize start");
  check(cudaEventSynchronize(disabled), "synchronize timing-disabled event");
  check(cudaEventSynchronize(stop), "synchronize stop");

  measure("start_disabled", disabled, stop);
  measure("stop_disabled", start, disabled);
  measure("both_enabled", start, stop, true);

  check(cudaEventDestroy(stop), "destroy stop");
  check(cudaEventDestroy(disabled), "destroy timing-disabled event");
  check(cudaEventDestroy(start), "destroy start");
  check(cudaStreamDestroy(stream), "destroy stream");
  check(cudaFree(device), "free device buffer");
}
