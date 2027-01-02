#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if !defined(PROBE_SETUP_ONLY)
using ParamCount = cudaError_t (CUDARTAPI *)(const void*, std::size_t*);
static_assert(std::is_same_v<decltype(&cudaFuncGetParamCount), ParamCount>);

struct CountOutput {
  std::size_t before;
  std::size_t count;
  std::size_t after;
};

static void measure(const char* label, cudaKernel_t kernel) {
  constexpr CountOutput initial{0x13579bdf, 999, 0x2468ace0};
  CountOutput out = initial;
  const auto status = cudaFuncGetParamCount(static_cast<const void*>(kernel), &out.count);
  std::printf("%s status=%d count=%zu guards=%d\n", label, static_cast<int>(status), out.count,
              out.before == initial.before && out.after == initial.after);
}
#endif

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

int main() {
  const char ptx[] = R"ptx(
.version 8.8
.target sm_121
.address_size 64
.visible .entry no_params() { ret; }
.visible .entry mixed_params(.param .u64 a, .param .u8 b, .param .u32 c) { ret; }
)ptx";
  cudaLibrary_t library = nullptr;
  cudaKernel_t no_params = nullptr, mixed_params = nullptr;
  check(cudaSetDevice(0), "select device");
  check(cudaLibraryLoadData(&library, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0), "load PTX");
  check(cudaLibraryGetKernel(&no_params, library, "no_params"), "get no_params");
  check(cudaLibraryGetKernel(&mixed_params, library, "mixed_params"), "get mixed_params");
  if (!no_params || !mixed_params || no_params == mixed_params) {
    std::fprintf(stderr, "expected two distinct live kernel handles\n");
    return 2;
  }
#if !defined(PROBE_SETUP_ONLY)
  measure("no_params", no_params);
  measure("mixed_params", mixed_params);
#endif
  check(cudaLibraryUnload(library), "unload PTX library");
  std::puts("library_setup_and_unload=0 distinct_kernels=1");
}
