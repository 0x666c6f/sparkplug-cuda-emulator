// SPDX-License-Identifier: Apache-2.0
// The constants of <cuda/std/numbers>, by name and as variable templates, read in a kernel: the same source for nvcc and for the emulator.
// numbers IN OUT: IN is not read (it has one word); OUT gets 13 constants x (float, double) x (name, _v template), 8 bytes each.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numbers>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
namespace n = cuda::std::numbers;
static_assert(cuda::std::is_same_v<decltype(n::pi), const double> && cuda::std::is_same_v<decltype(n::pi_v<float>), const float>);
static_assert(n::pi_v<double> == n::pi && n::e_v<double> == n::e);
template <class T> __device__ uint64_t word(T v) { uint64_t w = 0; memcpy(&w, &v, sizeof v); return w; }
template <class T> __device__ void named(uint64_t* o);
template <> __device__ void named<double>(uint64_t* o) {
  const double v[13] = {n::e, n::log2e, n::log10e, n::pi, n::inv_pi, n::inv_sqrtpi, n::ln2, n::ln10, n::sqrt2, n::sqrt3, n::inv_sqrt3, n::egamma, n::phi};
  for (int i = 0; i < 13; ++i) o[i] = word(v[i]);
}
template <> __device__ void named<float>(uint64_t* o) {  // no names for float: the _v templates, through a volatile copy
  volatile float v[13] = {n::e_v<float>, n::log2e_v<float>, n::log10e_v<float>, n::pi_v<float>, n::inv_pi_v<float>, n::inv_sqrtpi_v<float>, n::ln2_v<float>, n::ln10_v<float>,
                          n::sqrt2_v<float>, n::sqrt3_v<float>, n::inv_sqrt3_v<float>, n::egamma_v<float>, n::phi_v<float>};
  for (int i = 0; i < 13; ++i) o[i] = word(float(v[i]));
}
template <class T> __device__ void templates(uint64_t* o) {
  T v[13] = {n::e_v<T>, n::log2e_v<T>, n::log10e_v<T>, n::pi_v<T>, n::inv_pi_v<T>, n::inv_sqrtpi_v<T>, n::ln2_v<T>, n::ln10_v<T>, n::sqrt2_v<T>, n::sqrt3_v<T>, n::inv_sqrt3_v<T>, n::egamma_v<T>, n::phi_v<T>};
#ifdef FAULT_SWAP  // inv_pi and inv_sqrtpi change places
  T t = v[4]; v[4] = v[5]; v[5] = t;
#endif
  for (int i = 0; i < 13; ++i) o[i] = word(v[i]);
}
struct Kernel { __device__ void operator()(uint64_t* out) const {
  if (threadIdx.x == 0) named<float>(out); if (threadIdx.x == 1) templates<float>(out + 13); if (threadIdx.x == 2) named<double>(out + 26); if (threadIdx.x == 3) templates<double>(out + 39);
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t* out; uint64_t h[52]; FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&out, sizeof h) || cudaMemset(out, 0xC3, sizeof h)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(1)), Kernel{}, out); stream.sync();
  if (cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost) || std::fwrite(h, 8, 52, to) != 52) return 1;
  return std::fclose(to);
}
