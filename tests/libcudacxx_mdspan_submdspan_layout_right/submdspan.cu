// SPDX-License-Identifier: Apache-2.0
// cuda::std::submdspan of a layout_right source, for slices whose extents, strides and offsets CCCL 3.5.0 computes as ISO C++26 does:
// each result's layout type (as CCCL 3.5.0 gives it), extents, strides, offset, span and properties, and the backing offset of every element. The same source for nvcc and the emulator.
// submdspan IN OUT   IN from check.py --inputs names the cases, which are fixed here; OUT has the words
#include <cuda/std/array>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
constexpr char kHead[] = "submdspan layout_right 3x4 static and dynamic, 5 slices\n";
using P = cuda::std::pair<size_t, size_t>;
constexpr auto F = cuda::std::full_extent;
#ifdef FAULT_WRONG_MAPPING  // the source as layout_left: the same slices on another mapping
using Source = cuda::std::layout_left;
#else
using Source = cuda::std::layout_right;
#endif
template <class L> constexpr uint32_t code() {
  return cuda::std::is_same_v<L, cuda::std::layout_right> ? 1 : cuda::std::is_same_v<L, cuda::std::layout_left> ? 2 : cuda::std::is_same_v<L, cuda::std::layout_stride> ? 3 : 0;
}
template <class S> void words(std::vector<uint32_t>& out, const S& s, const uint32_t* base) {
  out.push_back(code<typename S::layout_type>()); out.push_back(uint32_t(S::rank()));
  // extents, then strides, of the ranks it has; 0xFFFFFFFF for those it has not (a result of rank 0 has no stride to ask)
  if constexpr (S::rank() == 0) out.insert(out.end(), {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu});
  else if constexpr (S::rank() == 1) out.insert(out.end(), {uint32_t(s.extent(0)), 0xFFFFFFFFu, uint32_t(s.stride(0)), 0xFFFFFFFFu});
  else out.insert(out.end(), {uint32_t(s.extent(0)), uint32_t(s.extent(1)), uint32_t(s.stride(0)), uint32_t(s.stride(1))});
  out.insert(out.end(), {uint32_t(s.data_handle() - base), uint32_t(s.mapping().required_span_size()), uint32_t(s.is_unique()), uint32_t(s.is_exhaustive()), uint32_t(s.is_strided())});
  if constexpr (S::rank() == 0) out.push_back(uint32_t(&s() - base));
  else if constexpr (S::rank() == 1) for (size_t i = 0; i < s.extent(0); i++) out.push_back(uint32_t(&s(i) - base));
  else for (size_t i = 0; i < s.extent(0); i++) for (size_t j = 0; j < s.extent(1); j++) out.push_back(uint32_t(&s(i, j) - base));
}
template <class M> void all(std::vector<uint32_t>& out, M src, const uint32_t* base) {
  words(out, cuda::std::submdspan(src, P{0, 3}, P{1, 3}), base);     // two ranges
  words(out, cuda::std::submdspan(src, P{1, 3}, P{0, 2}), base);     // two ranges, the other way
  words(out, cuda::std::submdspan(src, F, size_t{2}), base);         // a column: rank 1
  words(out, cuda::std::submdspan(src, F, F), base);                 // the whole
  words(out, cuda::std::submdspan(src, size_t{2}, size_t{1}), base); // one element: rank 0
}
// Not compared: CCCL 3.5.0 gives (full_extent, pair) on layout_right as layout_right with strides [2, 1], where ISO C++26 gives
// layout_stride with [4, 1] (cuda/std/__mdspan/submdspan_mapping.h, __can_layout_right). nvcc 13.5 gives the same; see README.md.
int main(int argc, char** argv) {
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {};
  const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  static_assert(sizeof kHead < sizeof head, "the name of the inputs has to fit");
  if (from) std::fclose(from);
  FILE* to = known ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  static uint32_t backing[12]; std::vector<uint32_t> out;
  all(out, cuda::std::mdspan<uint32_t, cuda::std::extents<size_t, 3, 4>, Source>(backing), backing);
  all(out, cuda::std::mdspan<uint32_t, cuda::std::dextents<size_t, 2>, Source>(backing, 3, 4), backing);
  return std::fwrite(out.data(), 4, out.size(), to) != out.size() || std::fclose(to);
}
