// SPDX-License-Identifier: Apache-2.0
// cuda::std::initializer_list in a kernel: the same source for nvcc and for the emulator.
// initializer_list IN OUT: IN has 2,048 rows of 8 words; OUT gets 8 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/algorithm>
#include <cuda/std/initializer_list>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
static_assert(cs::is_same_v<decltype(cs::initializer_list<int>{}.size()), cs::size_t>);
__device__ uint64_t walk(cs::initializer_list<int32_t> l) { uint64_t h = l.size(); for (const int32_t* p = l.begin(); p != l.end(); ++p) h = h * 1000003u + uint32_t(*p); return h; }
__device__ uint64_t back(cs::initializer_list<int32_t> l) { uint64_t h = 0; for (auto p = cs::rbegin(l); p != cs::rend(l); ++p) h = h * 31u + uint32_t(*p); return h; }
struct Kernel { __device__ void operator()(const int32_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const int32_t* x = in + 8 * r; uint64_t* o = out + 8 * r;
  o[0] = walk({x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]}); o[1] = walk({}); o[2] = walk({x[3]});
  o[3] = back({x[0], x[1], x[2], x[3], x[4]});
  o[4] = uint32_t(cs::min({x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]}));
#ifdef FAULT_FIRST  // the first of the list where the largest is asked for
  o[5] = uint32_t(*cs::initializer_list<int32_t>{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]}.begin());
#else
  o[5] = uint32_t(cs::max({x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]}));
#endif
  const auto mm = cs::minmax({x[4], x[5], x[6], x[7]}); o[6] = uint32_t(mm.first) | uint64_t(uint32_t(mm.second)) << 32;
  o[7] = cs::size(cs::initializer_list<int32_t>{x[1], x[2], x[3]}) | uint64_t(cs::empty(cs::initializer_list<int32_t>{})) << 32;
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; int32_t* in; uint64_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<int32_t> h(kRows * 8); std::vector<uint64_t> g(kRows * 8);
  if (!from || !to || std::fread(h.data(), 4, kRows * 8, from) != kRows * 8 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 64) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 64)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const int32_t*)in, out); stream.sync();
  if (cudaMemcpy(g.data(), out, kRows * 64, cudaMemcpyDeviceToHost) || std::fwrite(g.data(), 8, kRows * 8, to) != kRows * 8) return 1;
  return std::fclose(to);
}
