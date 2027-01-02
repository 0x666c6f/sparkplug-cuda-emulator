// SPDX-License-Identifier: Apache-2.0
// The views of <cuda/std/ranges> in a kernel: the same source for nvcc and for the emulator.
// ranges IN OUT: IN has 2,048 rows of 18 words (16 int32_t, a count, a bound); OUT gets 16 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/ranges>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; namespace rv = cuda::std::ranges::views; namespace rg = cuda::std::ranges;
template <class R> __device__ uint64_t fold(R&& r) { uint64_t h = 0x811C9DC5u; for (auto&& x : r) h = (h ^ uint64_t(uint32_t(x))) * 0x100000001B3ull; return h; }
template <class R> __device__ uint64_t count(R&& r) { uint64_t n = 0; for (auto&& x : r) { (void)x; ++n; } return n; }
struct Kernel { __device__ void operator()(const int32_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const int32_t* x = in + 18 * r; uint64_t* o = out + 16 * r;
  cs::array<int32_t, 16> a; for (int i = 0; i < 16; ++i) a[i] = x[i]; const int k = int(uint32_t(x[16]) % 17u); const int32_t bound = x[17];
  auto small = [=](int32_t v) { return v < bound; };
  o[0] = fold(rv::iota(bound, bound + k)); o[1] = fold(a | rv::take(k)); o[2] = fold(a | rv::drop(k));
  o[3] = fold(a | rv::filter(small)); o[4] = count(a | rv::filter(small));
  o[5] = fold(a | rv::transform([](int32_t v) { return int32_t(uint32_t(v) * 3u + 1u); }));
#ifdef FAULT_FORWARD  // the range forward where reverse is asked for
  o[6] = fold(a);
#else
  o[6] = fold(a | rv::reverse);
#endif
  o[7] = fold(a | rv::take_while(small)); o[8] = fold(a | rv::drop_while(small));
  o[9] = fold(rv::single(bound)); o[10] = fold(rv::repeat(bound, k)); o[11] = fold(rv::counted(a.begin() + (16 - k), k));
  o[12] = fold(rg::subrange(a.begin() + k / 2, a.end() - k / 2)); o[13] = rg::size(a | rv::take(k)) | uint64_t(rg::empty(a | rv::drop(k))) << 32;
  o[14] = fold(a | rv::drop(k / 3) | rv::take(5) | rv::reverse | rv::transform([](int32_t v) { return v ^ 0x5A5A; }));
  o[15] = fold(rv::zip(a, rv::iota(0)) | rv::transform([](auto p) { return cs::get<0>(p) + cs::get<1>(p); }));
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; int32_t* in; uint64_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<int32_t> h(kRows * 18); std::vector<uint64_t> g(kRows * 16);
  if (!from || !to || std::fread(h.data(), 4, kRows * 18, from) != kRows * 18 || cudaMalloc(&in, kRows * 72) || cudaMalloc(&out, kRows * 128) || cudaMemcpy(in, h.data(), kRows * 72, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 128)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const int32_t*)in, out); stream.sync();
  if (cudaMemcpy(g.data(), out, kRows * 128, cudaMemcpyDeviceToHost) || std::fwrite(g.data(), 8, kRows * 16, to) != kRows * 16) return 1;
  return std::fclose(to);
}
