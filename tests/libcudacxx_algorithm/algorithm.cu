// SPDX-License-Identifier: Apache-2.0
// The algorithms of <cuda/std/algorithm> on 16 int32_t in a kernel: the same source for nvcc and for the emulator.
// algorithm IN OUT: IN has 2,048 rows of 18 words (16 values, a key, a count); OUT gets 68 words for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
using A = cs::array<int32_t, 16>;
static_assert(cs::clamp(5, 1, 3) == 3 && cs::min({4, 2, 8}) == 2 && cs::max(1, 2) == 2);
constexpr int kIn = 18, kOut = 68;
struct Kernel { __device__ void operator()(const int32_t* in, uint32_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const int32_t* x = in + kIn * r; uint32_t* o = out + kOut * r;
  A v; cs::copy(x, x + 16, v.begin()); const int32_t key = x[16]; const int k = int(uint32_t(x[17]) % 16u);
  // CCCL 3.5 has no public sort or nth_element: partial_sort of all, and partial_sort_copy of the first k + 1
  A s = v; cs::partial_sort(s.begin(), s.end(), s.end()); for (int i = 0; i < 16; ++i) o[i] = uint32_t(s[i]);
  A t = v; cs::rotate(t.begin(), t.begin() + k, t.end()); for (int i = 0; i < 16; ++i) o[16 + i] = uint32_t(t[i]);
  A u = s; o[32] = uint32_t(cs::unique(u.begin(), u.end()) - u.begin());
  A n; cs::partial_sort_copy(v.begin(), v.end(), n.begin(), n.begin() + k + 1); o[33] = uint32_t(n[k]);
  o[34] = uint32_t(cs::min_element(v.begin(), v.end()) - v.begin()); o[35] = uint32_t(cs::max_element(v.begin(), v.end()) - v.begin());
  o[36] = uint32_t(cs::count(v.begin(), v.end(), key)); o[37] = uint32_t(cs::find(v.begin(), v.end(), key) - v.begin());
  o[38] = uint32_t(cs::lower_bound(s.begin(), s.end(), key) - s.begin());
#ifdef FAULT_UPPER  // lower_bound where upper_bound is asked for
  o[39] = uint32_t(cs::lower_bound(s.begin(), s.end(), key) - s.begin());
#else
  o[39] = uint32_t(cs::upper_bound(s.begin(), s.end(), key) - s.begin());
#endif
  o[40] = cs::binary_search(s.begin(), s.end(), key); o[41] = cs::is_sorted(v.begin(), v.end());
  o[42] = cs::all_of(v.begin(), v.end(), [](int32_t y) { return y >= 0; }); o[43] = cs::any_of(v.begin(), v.end(), [=](int32_t y) { return y == key; });
  o[44] = cs::none_of(v.begin(), v.end(), [](int32_t y) { return y < 0; });
  o[45] = cs::lexicographical_compare(v.begin(), v.end(), s.begin(), s.end()); o[46] = cs::equal(v.begin(), v.end(), s.begin());
  A p = v; o[47] = cs::next_permutation(p.begin(), p.end()); for (int i = 0; i < 16; ++i) o[48 + i] = uint32_t(p[i]);
  o[64] = uint32_t(cs::clamp(key, s[0], s[15])); o[65] = uint32_t(cs::adjacent_find(v.begin(), v.end()) - v.begin());
  A w = v; cs::reverse(w.begin(), w.end()); o[66] = cs::is_permutation(v.begin(), v.end(), w.begin());
  auto mm = cs::minmax_element(v.begin(), v.end()); o[67] = uint32_t(mm.first - v.begin()) | uint32_t(mm.second - v.begin()) << 8;
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; int32_t* in; uint32_t* out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint32_t> h(kRows * kOut);
  if (!from || !to || std::fread(h.data(), 4, kRows * kIn, from) != kRows * kIn || cudaMalloc(&in, kRows * kIn * 4) || cudaMalloc(&out, kRows * kOut * 4) || cudaMemcpy(in, h.data(), kRows * kIn * 4, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * kOut * 4)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const int32_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * kOut * 4, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 4, kRows * kOut, to) != kRows * kOut) return 1;
  return std::fclose(to);
}
