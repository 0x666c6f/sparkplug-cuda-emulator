// SPDX-License-Identifier: Apache-2.0
// cuda::std::exp2 and cuda::std::log10 of __half and __nv_bfloat16 in a kernel, for every bit pattern. libcu++ chooses ::hexp2 and ::hlog10
// for device code and a detour through float for the host (NV_IF_ELSE_TARGET); a kernel has to get the first. The same source for nvcc
// and for the emulator.
// half_exp2_log10 IN OUT: IN is not read; OUT gets, for each type and each of the 65,536 patterns, exp2 and log10 as 2 words of 2 bytes.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;

template <class T> struct Kernel { __device__ void operator()(uint16_t* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const T v = cs::bit_cast<T>(uint16_t(i));
#ifdef FAULT_HOST_BRANCH  // what libcu++'s host branch computes: through float
  out[2 * i] = cs::bit_cast<uint16_t>(T(::exp2f(float(v)))); out[2 * i + 1] = cs::bit_cast<uint16_t>(T(::log10f(float(v))));
#else
  out[2 * i] = cs::bit_cast<uint16_t>(cs::exp2(v)); out[2 * i + 1] = cs::bit_cast<uint16_t>(cs::log10(v));
#endif
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint16_t* d; std::vector<uint16_t> h(2 * 65536 * 2); FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&d, h.size() * 2) || cudaMemset(d, 0xC3, h.size() * 2)) return 1;
  const auto config = cuda::make_config(cuda::block_dims<256>(), cuda::grid_dims(256));
  cuda::launch(stream, config, Kernel<__half>{}, d); cuda::launch(stream, config, Kernel<__nv_bfloat16>{}, d + 2 * 65536); stream.sync();
  if (cudaMemcpy(h.data(), d, h.size() * 2, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 2, h.size(), to) != h.size()) return 1;
  return std::fclose(to);
}
