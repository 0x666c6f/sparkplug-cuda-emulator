// SPDX-License-Identifier: Apache-2.0
// cuda::std::expected<int32_t, uint16_t> in a kernel: the same source for nvcc and for the emulator.
// expected IN OUT: IN has 2,048 rows of 4 words (has a value, value, error, other); OUT gets 12 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/expected>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
using E = cs::expected<int32_t, uint16_t>;
static_assert(cs::is_same_v<E::value_type, int32_t> && cs::is_same_v<E::error_type, uint16_t> && cs::is_trivially_copyable_v<E>);
static_assert(E{7}.value() == 7 && E{cs::unexpect, uint16_t(3)}.error() == 3 && !E{cs::unexpected<uint16_t>(1)}.has_value());
__device__ uint64_t bits(const E& e) { return e.has_value() ? uint64_t(uint32_t(*e)) : (uint64_t(e.error()) | 1ull << 32); }
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 4 * r; uint64_t* o = out + 12 * r;
  const int32_t v = int32_t(uint32_t(x[1])), w = int32_t(uint32_t(x[3])); const uint16_t err = uint16_t(x[2]);
  const E a = x[0] & 1 ? E{v} : E{cs::unexpect, err};
  o[0] = a.has_value(); o[1] = bool(a); o[2] = uint32_t(a.value_or(w)); o[3] = a.has_value() ? uint16_t(w) : a.error();  // CCCL 3.5 has no error_or
  // and_then: half of an even number, or the error 0xBAD; transform: the value times 3, in unsigned arithmetic
  o[4] = bits(a.and_then([](int32_t y) { return y % 2 == 0 ? E{y / 2} : E{cs::unexpect, uint16_t(0xBAD)}; }));
  o[5] = bits(a.transform([](int32_t y) { return int32_t(uint32_t(y) * 3u); }));
  o[6] = bits(a.or_else([](uint16_t e) { return e < 0x100 ? E{int32_t(e)} : E{cs::unexpect, uint16_t(e ^ 0xFFFF)}; }));
#ifdef FAULT_TRANSFORM_VALUE  // transform_error that touches the value instead
  o[7] = bits(a.transform([](int32_t y) { return y + 1; }));
#else
  o[7] = bits(a.transform_error([](uint16_t e) { return uint16_t(e + 1); }));
#endif
  o[8] = a == w; o[9] = a == cs::unexpected<uint16_t>(err); o[10] = a == E{w};
  E b = a; b = cs::unexpected<uint16_t>(uint16_t(w)); o[11] = bits(b);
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
