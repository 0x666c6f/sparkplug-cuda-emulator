// SPDX-License-Identifier: Apache-2.0
// cuda::std::inplace_vector<int32_t, 8> in a kernel: the same source for nvcc and for the emulator.
// inplace_vector IN OUT: IN has 2,048 rows of 16 words; OUT gets 16 words for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/inplace_vector>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
using V = cs::inplace_vector<int32_t, 8>;
static_assert(V::capacity() == 8 && V{}.size() == 0 && cs::is_trivially_copyable_v<V>);
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint32_t* x = in + 16 * r; uint32_t* o = out + 16 * r;
  V v; const uint32_t n = x[12] % 9u; for (uint32_t i = 0; i < n; ++i) v.push_back(int32_t(x[i]));
  o[0] = v.try_push_back(int32_t(x[8])).has_value();  // an optional<int32_t&> in CCCL 3.5, empty only when full
  if (v.size() < v.capacity()) { const uint32_t at = x[13] % uint32_t(v.size() + 1); v.insert(v.begin() + at, int32_t(x[9])); }
  if (!v.empty()) {
#ifdef FAULT_ERASE_NEXT  // erases the element after the one asked for, where there is one
    const uint32_t e = x[14] % uint32_t(v.size()); v.erase(v.begin() + (e + 1 < v.size() ? e + 1 : e));
#else
    v.erase(v.begin() + x[14] % uint32_t(v.size()));
#endif
  }
  v.resize(x[15] % 9u, int32_t(-1));
  o[1] = uint32_t(v.size()); o[2] = v.empty(); o[3] = v.empty() ? 0xEEEEu : uint32_t(v.front()); o[4] = v.empty() ? 0xEEEEu : uint32_t(v.back());
  for (uint32_t i = 0; i < 8; ++i) o[5 + i] = i < v.size() ? uint32_t(v[i]) : 0xEEEEu;
  V w(v.begin(), v.end()); o[13] = w == v; if (!w.empty()) w.pop_back(); o[14] = w < v; o[15] = uint32_t(w.size());
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * 16);
  if (!from || !to || std::fread(h.data(), 4, kRows * 16, from) != kRows * 16 || cudaMalloc(&in, kRows * 64) || cudaMalloc(&out, kRows * 64) || cudaMemcpy(in, h.data(), kRows * 64, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 64)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 64, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * 16, to) != kRows * 16) return 1;
  return std::fclose(to);
}
