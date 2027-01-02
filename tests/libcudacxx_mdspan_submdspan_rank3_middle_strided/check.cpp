// SPDX-License-Identifier: Apache-2.0
// EMU-LCX-MDSPAN-RANK3-STRIDED-DYNAMIC-SLICE-AUDIT:
// Dynamic-extents rank-3 (dextents<size_t, 3>(2, 7, 3)) layout_right source
// sliced on its middle axis (dim 1) with a nonunit-step strided_slice (step 2)
// while retaining both outer axes (dim 0 and dim 2) via full_extent.
// Verifies layout_right -> layout_stride demotion, rank-3 dynamic extents
// [2, 3, 3], strides [21, 6, 1], mapping/handle/element backing offsets,
// 24/42 untouched backing words, wrong-axis and wrong-offset runtime controls,
// and wrong-layout compile control.
#include <cuda_runtime.h>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include <cstdio>

namespace {

constexpr size_t kD0 = 2;
constexpr size_t kD1 = 7;
constexpr size_t kD2 = 3;
constexpr size_t kBufLen = kD0 * kD1 * kD2;  // 42 words
constexpr size_t kMetaCount = 9;
constexpr size_t kMaxElems = 18;
constexpr size_t kOutWords = kBufLen + kMetaCount + kMaxElems;  // 69 words

__host__ __device__ void run_rank3_middle_strided_submdspan(uint32_t* out) {
  uint32_t* buf = out;
  uint32_t* meta = out + kBufLen;

  for (size_t i = 0; i < kMetaCount + kMaxElems; ++i) {
    meta[i] = 0xFFFFFFFFu;
  }

  using ext_t = cuda::std::dextents<size_t, 3>;
  using md_t = cuda::std::mdspan<uint32_t, ext_t, cuda::std::layout_right>;

  md_t src(buf, ext_t{kD0, kD1, kD2});
  for (size_t i0 = 0; i0 < kD0; ++i0) {
    for (size_t i1 = 0; i1 < kD1; ++i1) {
      for (size_t i2 = 0; i2 < kD2; ++i2) {
        src.accessor().access(src.data_handle(), src.mapping()(i0, i1, i2)) =
            0xF1000000u | (static_cast<uint32_t>(i0) << 12) |
            (static_cast<uint32_t>(i1) << 8) | static_cast<uint32_t>(i2);
      }
    }
  }

#ifdef FAULT_WRONG_AXIS
  const cuda::std::strided_slice<size_t, size_t, size_t> bad_inner_slice{0, 3, 2};
  auto mr = cuda::std::submdspan_mapping(
      src.mapping(), cuda::std::full_extent, cuda::std::full_extent, bad_inner_slice);
  auto sub = cuda::std::submdspan(
      src, cuda::std::full_extent, cuda::std::full_extent, bad_inner_slice);
#else
#ifdef FAULT_WRONG_OFFSET
  const cuda::std::strided_slice<size_t, size_t, size_t> mid_slice{2, 5, 2};
#else
  const cuda::std::strided_slice<size_t, size_t, size_t> mid_slice{1, 6, 2};
#endif
  auto mr = cuda::std::submdspan_mapping(
      src.mapping(), cuda::std::full_extent, mid_slice, cuda::std::full_extent);
  auto sub = cuda::std::submdspan(
      src, cuda::std::full_extent, mid_slice, cuda::std::full_extent);
#endif

#ifdef FAULT_WRONG_LAYOUT
  static_assert(cuda::std::is_same_v<decltype(sub)::layout_type, cuda::std::layout_right>,
                "deliberate wrong layout_type");
#else
  static_assert(cuda::std::is_same_v<decltype(sub)::layout_type, cuda::std::layout_stride>,
                "middle-axis nonunit strided_slice must demote layout_right to layout_stride");
#endif
  static_assert(decltype(sub)::rank() == 3);
  static_assert(decltype(sub)::static_extent(0) == cuda::std::dynamic_extent);
  static_assert(decltype(sub)::static_extent(1) == cuda::std::dynamic_extent);
  static_assert(decltype(sub)::static_extent(2) == cuda::std::dynamic_extent);

  meta[0] = static_cast<uint32_t>(sub.extent(0));
  meta[1] = static_cast<uint32_t>(sub.extent(1));
  meta[2] = static_cast<uint32_t>(sub.extent(2));
  meta[3] = static_cast<uint32_t>(sub.stride(0));
  meta[4] = static_cast<uint32_t>(sub.stride(1));
  meta[5] = static_cast<uint32_t>(sub.stride(2));
  meta[6] = static_cast<uint32_t>(mr.offset);
  meta[7] = static_cast<uint32_t>(sub.data_handle() - buf);
  meta[8] = static_cast<uint32_t>(sub.size());

  size_t pos = kMetaCount;
  for (size_t i0 = 0; i0 < sub.extent(0); ++i0) {
    for (size_t i1 = 0; i1 < sub.extent(1); ++i1) {
      for (size_t i2 = 0; i2 < sub.extent(2); ++i2) {
        uint32_t* p = &sub.accessor().access(sub.data_handle(), sub.mapping()(i0, i1, i2));
        *p += 0x00100000u;
        if (pos < kMetaCount + kMaxElems) {
          meta[pos++] = static_cast<uint32_t>(p - buf);
        }
      }
    }
  }
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_rank3_middle_strided_submdspan(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
