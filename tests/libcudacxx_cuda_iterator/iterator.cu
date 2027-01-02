// SPDX-License-Identifier: Apache-2.0
// <cuda/iterator> in a kernel: counting, constant, transform, zip, zip_transform, permutation, strided, discard, tabulate_output,
// transform_output, transform_input_output and shuffle iterators, and zip_function. The same source for nvcc and for the emulator.
// iterator IN OUT: IN has 2,048 rows of 8 words of 4 bytes; OUT gets 32 words of 4 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/launch>
#include <cuda/std/random>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
struct Triple { __host__ __device__ uint32_t operator()(uint32_t v) const { return 3u * v + 1u; } };
struct Mix { __host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a ^ (b << 7 | b >> 25); } };
struct Halve { __host__ __device__ uint32_t operator()(uint32_t v) const { return v >> 1; } };
struct Mark { uint32_t* out; __host__ __device__ void operator()(uint32_t index, uint32_t v) const { out[index] = v ^ (index * 0x9E3779B9u); } };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint32_t* x = in + 8 * r; uint32_t* o = out + 32 * r; const uint32_t k = x[7] % 8;
  const auto count = cuda::make_counting_iterator(x[0]);
  o[0] = count[k]; o[1] = uint32_t((count + 5) - count) + uint32_t(*(count + 3) == x[0] + 3) * 16;
  const auto same = cuda::make_constant_iterator(x[1], 4); o[2] = same[k] ^ uint32_t(same + 2 - same);
  o[3] = cuda::make_transform_iterator(x, Triple{})[k];
  const auto zip = cuda::make_zip_iterator(x, x + 4); const auto z = zip[k % 4]; o[4] = cs::get<0>(z) + cs::get<1>(z);
  o[5] = cuda::make_zip_transform_iterator(Mix{}, x, x + 1)[k % 7];
  o[6] = cuda::make_zip_function(Mix{})(cs::make_tuple(x[2], x[3]));
  const uint32_t idx[4] = {x[3] % 8, x[0] % 8, 7, 0};
#ifdef FAULT_DIRECT  // the index taken as it is, not looked up
  o[7] = x[k % 4];
#else
  o[7] = cuda::make_permutation_iterator(x, idx)[k % 4];
#endif
  o[8] = cuda::make_strided_iterator(in + 8 * r, 3)[k % 3]; o[9] = cuda::make_strided_iterator<cs::integral_constant<int, 2>>(x)[k % 4];
  auto drop = cuda::make_discard_iterator(); drop[3] = x[4]; *drop = x[5]; o[10] = uint32_t((drop + 9) - drop);
  uint32_t marks[8] = {}; auto tab = cuda::make_tabulate_output_iterator(Mark{marks}); for (uint32_t i = 0; i < 8; ++i) tab[i] = x[i];
  for (uint32_t i = 0; i < 8; ++i) o[11 + i] = marks[i];
  uint32_t halves[2] = {}; auto half = cuda::make_transform_output_iterator(halves, Halve{}); half[0] = x[6]; *(half + 1) = x[7];
  o[19] = halves[0]; o[20] = halves[1];
  uint32_t both[2] = {x[1], x[2]}; auto io = cuda::make_transform_input_output_iterator(both, Triple{}, Halve{});
  o[21] = io[1]; io[0] = x[3]; o[22] = both[0];
  // a shuffle of 0..n-1 by a random bijection, n from 1 to 64: its first eight
  const uint32_t n = x[6] % 64 + 1; const auto shuffle = cuda::make_shuffle_iterator(cuda::random_bijection<uint32_t>(n, cs::minstd_rand(x[5])), 0u);
  for (uint32_t i = 0; i < 8; ++i) o[23 + i] = i < n ? shuffle[i] : 0xFFFFFFFFu;
  uint32_t seen = 0; for (uint32_t i = 0; i < n && i < 32; ++i) seen |= 1u << (shuffle[i] % 32);
  o[31] = seen;
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint32_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * 32);
  if (!from || !to || std::fread(h.data(), 4, kRows * 8, from) != kRows * 8 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 128) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 128)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 128, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * 32, to) != kRows * 32) return 1;
  return std::fclose(to);
}
