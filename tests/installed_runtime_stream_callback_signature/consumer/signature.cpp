// Compile-only CUDA stream callback signature consumer.
#include <cuda_runtime_api.h>

#include <type_traits>

using ExpectedStreamCallback = void (CUDART_CB *)(cudaStream_t, cudaError_t, void *);
static_assert(std::is_same_v<cudaStreamCallback_t, ExpectedStreamCallback>,
              "cudaStreamCallback_t signature must match CUDA 13.5");

using ExpectedStreamAddCallback = cudaError_t (CUDARTAPI *)(
    cudaStream_t, cudaStreamCallback_t, void *, unsigned int);
static_assert(std::is_same_v<decltype(&cudaStreamAddCallback), ExpectedStreamAddCallback>,
              "cudaStreamAddCallback signature must match CUDA 13.5");

// The address-of expression is unevaluated; this translation unit makes no API call.
int signature_probe;
