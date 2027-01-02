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

int main() {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  void* device = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
  check(cudaEventCreate(&start), "create timing-enabled start");
  check(cudaEventCreate(&stop), "create timing-enabled stop");
  check(cudaMalloc(&device, 4096), "allocate device buffer");

  check(cudaEventRecord(start, stream), "record start");
  check(cudaMemsetAsync(device, 0x5a, 4096, stream), "enqueue device write");
  check(cudaEventRecord(stop, stream), "record stop");
  check(cudaEventSynchronize(start), "synchronize start");
  check(cudaEventSynchronize(stop), "synchronize stop");

  constexpr Output initial{0x13579bdf, -123.25f, 0x2468ace0};
  Output same = initial;
  const auto same_status = cudaEventElapsedTime(&same.milliseconds, start, start);
  std::printf("same_event status=%d bits=%08x guards=%d\n", static_cast<int>(same_status),
              static_cast<unsigned int>(bits(same.milliseconds)),
              same.before == initial.before && same.after == initial.after);
  Output distinct = initial;
  const auto distinct_status = cudaEventElapsedTime(&distinct.milliseconds, start, stop);
  const bool valid = std::isfinite(distinct.milliseconds) && distinct.milliseconds >= 0.0f;
  std::printf("two_events status=%d finite_nonnegative=%d guards=%d\n",
              static_cast<int>(distinct_status), valid,
              distinct.before == initial.before && distinct.after == initial.after);

  check(cudaEventDestroy(stop), "destroy stop");
  check(cudaEventDestroy(start), "destroy start");
  check(cudaStreamDestroy(stream), "destroy stream");
  check(cudaFree(device), "free device buffer");
}
