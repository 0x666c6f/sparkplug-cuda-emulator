// SPDX-License-Identifier: Apache-2.0
// cuda::std::variant in a kernel: the same source for nvcc and for the emulator.
// variant IN OUT: IN has 2,048 rows of 4 words (index a, bits a, index b, bits b); OUT gets 12 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/type_traits>
#include <cuda/std/variant>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
namespace cs = cuda::std;
using V = cs::variant<int8_t, int32_t, uint64_t, float, double>;
static_assert(cs::variant_size_v<V> == 5 && cs::is_same_v<cs::variant_alternative_t<3, V>, float> && sizeof(V) == 16);
static_assert(cs::is_trivially_copyable_v<V> && V{}.index() == 0);
template <class T> __device__ T value(uint64_t w) { T v; memcpy(&v, &w, sizeof v); return v; }
__device__ V make(uint64_t i, uint64_t w) {
  switch (i % 5) {
    case 0: return V{cs::in_place_index<0>, value<int8_t>(w)};
    case 1: return V{cs::in_place_index<1>, value<int32_t>(w)};
    case 2: return V{cs::in_place_index<2>, w};
    case 3: return V{cs::in_place_index<3>, value<float>(w)};
    default: return V{cs::in_place_index<4>, value<double>(w)};
  }
}
struct Bits { template <class T> __device__ uint64_t operator()(T v) const { uint64_t w = 0; memcpy(&w, &v, sizeof v); return w; } };
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 4 * r; uint64_t* o = out + 12 * r;
  V a = make(x[0], x[1]), b = make(x[2], x[3]);
  o[0] = a.index(); o[1] = cs::visit(Bits{}, a);
  o[2] = cs::holds_alternative<float>(a); o[3] = cs::get_if<int32_t>(&a) ? uint64_t(uint32_t(*cs::get_if<int32_t>(&a))) : 0xEEEEu;
  o[4] = a == b; o[5] = a < b; o[6] = a != b; o[7] = a >= b;
#ifdef FAULT_NO_SWAP  // swap leaves both as they were
  V c = a;
#else
  V c = a; c.swap(b);
#endif
  o[8] = c.index(); o[9] = cs::visit(Bits{}, c);
  c.emplace<int8_t>(int8_t(x[1] >> 8)); o[10] = c.index() | uint64_t(cs::visit(Bits{}, c)) << 8;
  o[11] = cs::visit([](auto p, auto q) -> uint64_t { return sizeof(p) * 16 + sizeof(q); }, a, b);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 12);
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 96) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 96)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 96, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 12, to) != kRows * 12) return 1;
  return std::fclose(to);
}
