#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
}

int main() {
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    require(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, -999) == cudaSuccess,
            "nonblocking stream creation failed");
    require(cudaEventCreate(&event) == cudaSuccess, "event creation failed");
    require(cudaEventRecord(event, stream) == cudaSuccess, "initial event record failed");
    require(cudaEventSynchronize(event) == cudaSuccess, "initial event synchronization failed");

    const auto refusal = cudaStreamWaitEvent(stream, event, 99u);
    require(refusal == cudaErrorInvalidValue, "wait flags 99 must return invalid value");
    require(cudaEventQuery(event) == cudaSuccess, "event query after refusal failed");
    require(cudaStreamQuery(stream) == cudaSuccess, "stream query after refusal failed");

    const auto accepted = cudaStreamWaitEvent(stream, event, cudaEventWaitDefault);
    require(accepted == cudaSuccess, "default wait with the same handles failed");
    require(cudaEventRecord(event, stream) == cudaSuccess, "event re-record after refusal failed");
    require(cudaStreamSynchronize(stream) == cudaSuccess, "stream synchronization after refusal failed");
    require(cudaEventQuery(event) == cudaSuccess, "re-recorded event did not complete");
    require(cudaEventDestroy(event) == cudaSuccess, "event destruction failed");
    require(cudaStreamDestroy(stream) == cudaSuccess, "stream destruction failed");
    std::printf("%d %d\n", static_cast<int>(refusal), static_cast<int>(accepted));
}
