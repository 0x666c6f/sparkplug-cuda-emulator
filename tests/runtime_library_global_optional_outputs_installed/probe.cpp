#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>

constexpr char ptx[] = R"ptx(.version 8.8
.target sm_121
.address_size 64
.visible .global .align 4 .u32 present = 305419896;
.visible .entry entry() { ret; }
)ptx";

struct Output {
    std::uint64_t before = 0x1122334455667788;
    void* address = nullptr;
    std::uint64_t between = 0x123456789abcdef0;
    std::size_t size = 999;
    std::uint64_t after = 0x8877665544332211;

    bool guards() const {
        return before == 0x1122334455667788 && between == 0x123456789abcdef0 &&
               after == 0x8877665544332211;
    }
};

using Lookup = cudaError_t (CUDARTAPI *)(void**, std::size_t*, cudaLibrary_t, const char*);
constexpr auto lookup = static_cast<Lookup>(&cudaLibraryGetGlobal);

bool check(const char* label, cudaError_t status, cudaError_t expected,
           const Output& out, void* sentinel) {
    const bool address = out.address == sentinel;
    const bool size = out.size == 999;
    std::printf("%s status=%d address_preserved=%d size_preserved=%d guards=%d\n",
                label, status, address, size, out.guards());
    return status == expected && address && size && out.guards();
}

int main() {
    cudaLibrary_t library = nullptr;
    if (cudaSetDevice(0) != cudaSuccess ||
        cudaLibraryLoadData(&library, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess ||
        !library) {
        return 2;
    }
    void* sentinel = nullptr;
    std::size_t size = 0;
    const auto lookupStatus = lookup(&sentinel, &size, library, "present");
    std::uint32_t value = 0;
    const bool live = lookupStatus == cudaSuccess && sentinel && size == sizeof(value) &&
        cudaMemcpy(&value, sentinel, sizeof(value), cudaMemcpyDeviceToHost) == cudaSuccess &&
        value == 0x12345678;
    std::printf("present status=%d size=%zu value_ok=%d\n", lookupStatus, size, live);

    Output addressOnly;
    addressOnly.address = sentinel;
    Output sizeOnly = addressOnly;
    bool ok = live;
    auto status = lookup(&addressOnly.address, nullptr, library, "missing");
    ok &= check("missing-address-only", status, cudaErrorSymbolNotFound, addressOnly, sentinel);
    status = lookup(nullptr, &sizeOnly.size, library, "missing");
    ok &= check("missing-size-only", status, cudaErrorSymbolNotFound, sizeOnly, sentinel);
    status = lookup(nullptr, nullptr, library, "present");
    std::printf("present-no-outputs status=%d\n", status);
    ok &= status == cudaErrorInvalidValue;

    const auto unloaded = cudaLibraryUnload(library);
    std::printf("unload status=%d\n", unloaded);
    return !(ok && unloaded == cudaSuccess);
}
