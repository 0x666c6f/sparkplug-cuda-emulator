// SPDX-License-Identifier: Apache-2.0
// <cuda/std/cstdlib> in a kernel: abs, labs, llabs, div, ldiv, lldiv, and malloc, aligned_alloc and free. The same source for nvcc and for the emulator.
// cstdlib IN OUT: IN has 2,048 rows of 4 words (two 32-bit numbers, two 64-bit numbers); OUT gets 10 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cstdlib>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
static_assert(cs::is_same_v<decltype(cs::div(7, 2)), cs::div_t> && cs::is_same_v<decltype(cs::lldiv(7ll, 2ll)), cs::lldiv_t> && cs::abs(-3) == 3 && cs::div(-7, 2).rem == -1);
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 4 * r; uint64_t* o = out + 10 * r;
  const int a = int(uint32_t(x[0])), b = int(uint32_t(x[1])); const long long c = (long long)x[2], d = (long long)x[3];
  o[0] = uint32_t(cs::abs(a)); o[1] = uint64_t(cs::llabs(c)); o[2] = uint64_t(cs::labs(long(c)));
  const cs::div_t q = cs::div(a, b); o[3] = uint32_t(q.quot) | uint64_t(uint32_t(q.rem)) << 32;
  const cs::lldiv_t p = cs::lldiv(c, d); o[4] = uint64_t(p.quot); o[5] = uint64_t(p.rem);
#ifdef FAULT_FLOOR  // the floored remainder of Python where C++ truncates
  const cs::ldiv_t l = cs::ldiv(long(c), long(d)); o[6] = uint64_t(l.rem < 0 && d > 0 ? l.rem + d : l.rem);
#else
  const cs::ldiv_t l = cs::ldiv(long(c), long(d)); o[6] = uint64_t(l.rem);
#endif
  // memory of the device heap: written, read back, and given back; its address is not compared, only its alignment
  auto* m = static_cast<uint32_t*>(cs::malloc(64)); auto* g = static_cast<uint64_t*>(cs::aligned_alloc(256, 512));
  o[7] = m != nullptr; o[8] = g != nullptr && reinterpret_cast<uintptr_t>(g) % 256 == 0;
  uint64_t s = 0; if (m && g) { for (uint32_t i = 0; i < 16; ++i) m[i] = a * i; for (uint32_t i = 0; i < 64; ++i) g[i] = c + i; for (uint32_t i = 0; i < 16; ++i) s += m[i] ^ g[4 * i]; }
  o[9] = s; cs::free(m); cs::free(g);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 10);
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 80) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 80)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 80, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 10, to) != kRows * 10) return 1;
  return std::fclose(to);
}
