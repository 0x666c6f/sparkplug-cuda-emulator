// SPDX-License-Identifier: Apache-2.0
// EMU-LCX-MDSPAN-SUBMDSPAN-SLICE-COVERAGE-MATRIX-01:
// Layout-preserving vs layout-demoting cuda::std::submdspan on layout_left (and
// contiguous-row scalar+full_extent on layout_right), verifying exact layout_type traits,
// extents, strides, offsets, and backing mutations, with wrong-axis & wrong-layout controls.
#include <cuda_runtime.h>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstdio>

namespace {

constexpr size_t kRows = 3, kCols = 4;
constexpr size_t kElems = kRows * kCols;  // 12
constexpr size_t kOutWords = 2 * kElems + 10;  // 34 words

__host__ __device__ void run_layout_preserve_submdspan(uint32_t* out) {
  uint32_t* buf_l = out;
  uint32_t* buf_r = out + kElems;
  uint32_t* meta = out + 2 * kElems;

  for (size_t i = 0; i < kElems; ++i) {
    buf_l[i] = 0x20000000u | static_cast<uint32_t>(i);
    buf_r[i] = 0x10000000u | static_cast<uint32_t>(i);
  }

  using ext_t = cuda::std::extents<size_t, kRows, kCols>;
  using md_l_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_left>;
  using md_r_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_right>;

  md_l_t src_l(buf_l);
  md_r_t src_r(buf_r);

#ifdef FAULT_WRONG_AXIS
  const cuda::std::pair<size_t, size_t> col_sub{2, 4};
#else
  const cuda::std::pair<size_t, size_t> col_sub{1, 3};
#endif
  const cuda::std::pair<size_t, size_t> row_sub{1, 3};

  // layout_left: (full_extent, range) preserves layout_left; (range, full_extent) demotes to layout_stride
  auto mr_lk = cuda::std::submdspan_mapping(src_l.mapping(), cuda::std::full_extent, col_sub);
  auto sub_lk = cuda::std::submdspan(src_l, cuda::std::full_extent, col_sub);
  auto mr_ld = cuda::std::submdspan_mapping(src_l.mapping(), row_sub, cuda::std::full_extent);
  auto sub_ld = cuda::std::submdspan(src_l, row_sub, cuda::std::full_extent);

  // layout_right: (scalar, full_extent) yields contiguous 1D row slice (stride 1, offset 4)
  auto mr_rs = cuda::std::submdspan_mapping(src_r.mapping(), size_t{1}, cuda::std::full_extent);
  auto sub_rs = cuda::std::submdspan(src_r, size_t{1}, cuda::std::full_extent);

  static_assert(cuda::std::is_same_v<decltype(sub_lk)::layout_type, cuda::std::layout_left>);
#ifdef FAULT_WRONG_LAYOUT
  static_assert(cuda::std::is_same_v<decltype(sub_ld)::layout_type, cuda::std::layout_left>,
                "deliberate wrong layout_type");
#else
  static_assert(cuda::std::is_same_v<decltype(sub_ld)::layout_type, cuda::std::layout_stride>);
  static_assert(cuda::std::is_same_v<decltype(sub_rs)::layout_type, cuda::std::layout_stride>);
#endif

  for (size_t r = 0; r < sub_lk.extent(0); ++r) {
    for (size_t c = 0; c < sub_lk.extent(1); ++c) {
      sub_lk.accessor().access(sub_lk.data_handle(), sub_lk.mapping()(r, c)) += 0x00200000u;
    }
  }
  for (size_t r = 0; r < sub_ld.extent(0); ++r) {
    for (size_t c = 0; c < sub_ld.extent(1); ++c) {
      sub_ld.accessor().access(sub_ld.data_handle(), sub_ld.mapping()(r, c)) += 0x00020000u;
    }
  }
  for (size_t c = 0; c < sub_rs.extent(0); ++c) {
    sub_rs.accessor().access(sub_rs.data_handle(), sub_rs.mapping()(c)) += 0x00100000u;
  }

  meta[0] = static_cast<uint32_t>(mr_lk.offset);
  meta[1] = static_cast<uint32_t>(mr_ld.offset);
  meta[2] = static_cast<uint32_t>(mr_rs.offset);
  meta[3] = static_cast<uint32_t>(sub_lk.stride(0));
  meta[4] = static_cast<uint32_t>(sub_lk.stride(1));
  meta[5] = static_cast<uint32_t>(sub_ld.stride(0));
  meta[6] = static_cast<uint32_t>(sub_ld.stride(1));
  meta[7] = static_cast<uint32_t>(sub_rs.stride(0));
  meta[8] = static_cast<uint32_t>(sub_lk.extent(0));
  meta[9] = static_cast<uint32_t>(sub_rs.extent(0));
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_layout_preserve_submdspan(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
