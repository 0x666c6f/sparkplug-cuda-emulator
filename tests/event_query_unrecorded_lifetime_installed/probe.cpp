#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

int main() {
  cudaStream_t stream = nullptr;
  cudaEvent_t completed = nullptr, fresh = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
  check(cudaEventCreateWithFlags(&completed, cudaEventDisableTiming), "create completed control");
  check(cudaEventRecord(completed, stream), "record control event");
  check(cudaStreamSynchronize(stream), "complete control recording");
  const auto initial_complete = cudaEventQuery(completed);

  check(cudaEventCreateWithFlags(&fresh, cudaEventDisableTiming), "create unrecorded event");
  if (fresh == nullptr || completed == nullptr || fresh == completed) {
    std::fprintf(stderr, "expected two distinct live event handles\n");
    return 2;
  }
  const auto unrecorded = cudaEventQuery(fresh);
  const auto independent_complete = cudaEventQuery(completed);
  check(cudaEventDestroy(fresh), "destroy still-unrecorded event");
  const auto surviving_complete = cudaEventQuery(completed);

  check(cudaEventDestroy(completed), "destroy completed event");
  check(cudaStreamDestroy(stream), "destroy stream");
  std::printf("initial_complete=%d\ndistinct_live_handles=1\nunrecorded=%d\nindependent_complete=%d\nsurviving_complete=%d\n",
              static_cast<int>(initial_complete), static_cast<int>(unrecorded),
              static_cast<int>(independent_complete), static_cast<int>(surviving_complete));
}
