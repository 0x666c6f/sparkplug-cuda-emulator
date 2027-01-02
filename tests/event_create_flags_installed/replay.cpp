#include <cuda_runtime_api.h>

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

using Guard = std::array<unsigned char, sizeof(cudaEvent_t)>;
constexpr Guard prefix{0xa1, 0x7c, 0x1d, 0x21, 0x35, 0x72, 0x6a, 0x0b};
constexpr Guard suffix{0xb3, 0x54, 0xd8, 0x63, 0x40, 0x9c, 0x79, 0x2e};

struct GuardedEvent {
    Guard before = prefix;
    cudaEvent_t event = nullptr;
    Guard after = suffix;
};
}
int main() {
    GuardedEvent output;
    unsigned flags = cudaEventBlockingSync | cudaEventDisableTiming;
    require(cudaEventCreateWithFlags(&output.event, flags) == cudaSuccess,
            "blocking untimed event creation must return 0");
    require(output.event != nullptr, "successful creation must write an event");
    require(output.before == prefix && output.after == suffix, "creation changed a guard");

    const cudaEvent_t event = output.event;
    require(cudaEventRecord(event, nullptr) == cudaSuccess, "record must return 0");
    require(cudaEventSynchronize(event) == cudaSuccess, "synchronize must return 0");
    require(cudaEventQuery(event) == cudaSuccess, "query must return 0");
    float elapsed = -123.0f;
    require(cudaEventElapsedTime(&elapsed, event, event) == cudaErrorInvalidResourceHandle,
            "untimed event elapsed-time query must return 400");
    require(elapsed == -123.0f, "elapsed-time refusal changed its output");

#ifdef EVENT_FLAGS_VALID_INSTEAD
    flags = cudaEventBlockingSync | cudaEventDisableTiming;
#else
    flags = cudaEventInterprocess;
#endif
    require(cudaEventCreateWithFlags(&output.event, flags) == cudaErrorInvalidValue,
            "IPC without disable-timing must return 1");
    require(output.event == event, "invalid flags changed the existing event");
    require(output.before == prefix && output.after == suffix, "invalid flags changed a guard");
    require(cudaEventQuery(event) == cudaSuccess, "original event must remain queryable");
    require(cudaEventDestroy(event) == cudaSuccess, "destroy must return 0");
    std::puts("valid and invalid event flags, original event and guards matched");
}
