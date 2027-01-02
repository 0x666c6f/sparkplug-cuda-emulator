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

using Guard = std::array<unsigned char, sizeof(cudaStream_t)>;
constexpr Guard before{0xf6, 0x9a, 0x1d, 0x33, 0xa2, 0x4b, 0x17, 0x81};
constexpr Guard after{0x2a, 0x79, 0x93, 0x55, 0xcc, 0x67, 0x10, 0xbd};
constexpr unsigned unsupported_bit = 0x2u;

struct GuardedStream {
    Guard left = before;
    cudaStream_t handle = nullptr;
    Guard right = after;
};
}

int main() {
    GuardedStream out;
    const auto accepted = cudaStreamCreateWithPriority(&out.handle, cudaStreamNonBlocking, 0);
    require(accepted == cudaSuccess && out.handle != nullptr,
            "nonblocking priority stream creation must succeed and write a handle");
    require(out.left == before && out.right == after, "valid creation changed a guard");
    const cudaStream_t original = out.handle;

    const auto refused = cudaStreamCreateWithPriority(
        &out.handle, cudaStreamNonBlocking | unsupported_bit, 0);
    require(refused == cudaErrorInvalidValue, "nonblocking plus flag bit 0x2 must return 1");
    require(out.handle == original, "invalid flags changed the existing stream handle");
    require(out.left == before && out.right == after, "invalid flags changed a guard");

    unsigned flags = 0;
    require(cudaStreamGetFlags(original, &flags) == cudaSuccess, "original stream flags query failed");
    require(flags == cudaStreamNonBlocking, "original stream flags changed");
    require(cudaStreamQuery(original) == cudaSuccess, "original stream query failed");
    require(cudaStreamDestroy(original) == cudaSuccess, "original stream destroy failed");
    std::printf("valid_status=%d refused_status=%d flags=%u handle_preserved=1 guards_preserved=1\n",
                static_cast<int>(accepted), static_cast<int>(refused), flags);
}
