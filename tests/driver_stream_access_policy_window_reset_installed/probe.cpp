#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

constexpr auto kWindow = CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW;
constexpr std::uint64_t kBefore = 0xa935e0c3f1972468ULL;
constexpr std::uint64_t kAfter = 0x1829db537ef1cc02ULL;
static_assert(sizeof(float) == sizeof(std::uint32_t));

struct Guarded {
    std::uint64_t before = kBefore;
    CUstreamAttrValue value;
    std::uint64_t after = kAfter;
};
static_assert(offsetof(Guarded, after) == offsetof(Guarded, value) + sizeof(CUstreamAttrValue));

void set_window(const char* label, CUstream stream, CUdeviceptr ptr, std::size_t size,
                float ratio, CUaccessProperty hit, CUaccessProperty miss) {
    CUstreamAttrValue value{};
    value.accessPolicyWindow = {reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr)),
                                size, ratio, hit, miss};
    std::printf("%s status=%d\n", label, int(cuStreamSetAttribute(stream, kWindow, &value)));
}

void read(const char* label, CUstream stream, CUdeviceptr base) {
    Guarded result;
    std::memset(&result.value, 0xa5, sizeof(result.value));
    const auto status = cuStreamGetAttribute(stream, kWindow, &result.value);
    std::printf("%s status=%d guards=%d,%d", label, int(status),
                result.before == kBefore, result.after == kAfter);
    if (status == CUDA_SUCCESS) {
        const auto& window = result.value.accessPolicyWindow;
        const auto pointer = reinterpret_cast<std::uintptr_t>(window.base_ptr);
        std::uint32_t ratio{};
        std::memcpy(&ratio, &window.hitRatio, sizeof(ratio));
        if (window.base_ptr) {
            std::printf(" offset=%llu", static_cast<unsigned long long>(pointer - base));
        } else {
            std::printf(" offset=null");
        }
        std::printf(" bytes=%zu ratio-bits=%08x hit=%d miss=%d", window.num_bytes,
                    static_cast<unsigned>(ratio), int(window.hitProp), int(window.missProp));
    }
    std::puts("");
}

int main() {
    CUdevice device{};
    CUcontext context{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuCtxCreate(&context, nullptr, 0, device) != CUDA_SUCCESS) return 2;

    CUdeviceptr base{};
    const auto allocation = cuMemAlloc(&base, 4096);
    std::printf("allocate status=%d\n", int(allocation));
    if (allocation != CUDA_SUCCESS || !base) return 3;

    CUstream source{}, target{}, witness{};
    const auto src = cuStreamCreate(&source, CU_STREAM_NON_BLOCKING);
    const auto dst = cuStreamCreate(&target, CU_STREAM_NON_BLOCKING);
    const auto third = cuStreamCreate(&witness, CU_STREAM_NON_BLOCKING);
    std::printf("create source=%d target=%d witness=%d\n", int(src), int(dst), int(third));
    if (src != CUDA_SUCCESS || dst != CUDA_SUCCESS || third != CUDA_SUCCESS ||
        !source || !target || !witness ||
        source == target || source == witness || target == witness) return 4;

    set_window("set-source", source, base, 256, 0.25f,
               CU_ACCESS_PROPERTY_PERSISTING, CU_ACCESS_PROPERTY_STREAMING);
    set_window("set-target", target, base + 1024, 512, 0.50f,
               CU_ACCESS_PROPERTY_STREAMING, CU_ACCESS_PROPERTY_NORMAL);
    set_window("set-witness", witness, base + 2048, 768, 0.75f,
               CU_ACCESS_PROPERTY_NORMAL, CU_ACCESS_PROPERTY_STREAMING);
    read("source-before", source, base);
    read("target-before", target, base);
    read("witness-before", witness, base);
    set_window("reset-target", target, 0, 0, 0.0f,
               CU_ACCESS_PROPERTY_NORMAL, CU_ACCESS_PROPERTY_NORMAL);
    read("source-after", source, base);
    read("target-after", target, base);
    read("witness-after", witness, base);

    const auto a = cuStreamDestroy(source);
    const auto b = cuStreamDestroy(target);
    const auto c = cuStreamDestroy(witness);
    const auto freed = cuMemFree(base);
    const auto destroyed = cuCtxDestroy(context);
    return a == CUDA_SUCCESS && b == CUDA_SUCCESS && c == CUDA_SUCCESS &&
           freed == CUDA_SUCCESS && destroyed == CUDA_SUCCESS ? 0 : 5;
}
