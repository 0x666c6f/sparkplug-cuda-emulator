// SPDX-License-Identifier: Apache-2.0
// Multi-axis rank-reducing cuda::std::submdspan slices on a 3D padded
// layout_stride source:
//   - Case A: 3D -> 1D (scalar dim 0, runtime strided_slice dim 1, scalar dim 2)
//   - Case B: 3D -> 0D (all-scalar rank-0 reduction)
// Verifies exact layout_type, rank, extents, strides, mapping/handle/element offsets,
// untouched backing words, wrong-axis and wrong-offset runtime controls, and
// wrong-rank compile control.
#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include <cstdio>

namespace {

constexpr size_t kBufLen = 128;
constexpr size_t kD0 = 2, kD1 = 5, kD2 = 4;
constexpr size_t kS0 = 61, kS1 = 11, kS2 = 2;
constexpr size_t kOutWords = kBufLen + 10;  // 138 words

__host__ __device__ void run_stride_rank_reduction(uint32_t* out) {
  uint32_t* buf = out;
  uint32_t* meta = out + kBufLen;

  for (size_t i = 0; i < kBufLen; ++i) {
    buf[i] = 0xC1000000u | static_cast<uint32_t>(i);
  }

  using ext3_t = cuda::std::extents<size_t, kD0, kD1, kD2>;
  using map3_t = cuda::std::layout_stride::mapping<ext3_t>;
  using md3_t = cuda::std::mdspan<uint32_t, ext3_t, cuda::std::layout_stride>;

  map3_t src_map(ext3_t{}, cuda::std::array<size_t, 3>{kS0, kS1, kS2});
  md3_t src(buf, src_map);

  for (size_t i = 0; i < kD0; ++i) {
    for (size_t j = 0; j < kD1; ++j) {
      for (size_t k = 0; k < kD2; ++k) {
        src.accessor().access(src.data_handle(), src.mapping()(i, j, k)) =
            0x9A000000u | (static_cast<uint32_t>(i) << 12) |
            (static_cast<uint32_t>(j) << 8) | static_cast<uint32_t>(k);
      }
    }
  }

#ifdef FAULT_WRONG_AXIS
  constexpr size_t kAxis0 = 0;
#else
  constexpr size_t kAxis0 = 1;
#endif
  const cuda::std::strided_slice<size_t, size_t, size_t> s1{1, 4, 2};

  // Case A: 3D -> 1D (drops outer dims 0 and 2, keeps middle dim 1 with step 2)
  auto mr_1d = cuda::std::submdspan_mapping(src.mapping(), kAxis0, s1, size_t{2});
  auto sub_1d = cuda::std::submdspan(src, kAxis0, s1, size_t{2});

  // Case B: 3D -> 0D (all-scalar rank-0 reduction)
  auto mr_0d = cuda::std::submdspan_mapping(src.mapping(), size_t{1}, size_t{2}, size_t{3});
  auto sub_0d = cuda::std::submdspan(src, size_t{1}, size_t{2}, size_t{3});

  static_assert(cuda::std::is_same_v<decltype(sub_1d)::layout_type, cuda::std::layout_stride>);
  static_assert(cuda::std::is_same_v<decltype(sub_0d)::layout_type, cuda::std::layout_stride>);
  static_assert(decltype(sub_0d)::rank() == 0);
#ifdef FAULT_WRONG_RANK
  static_assert(decltype(sub_1d)::rank() == 2, "deliberate wrong rank");
#else
  static_assert(decltype(sub_1d)::rank() == 1);
#endif

  meta[0] = static_cast<uint32_t>(sub_1d.extent(0));
  meta[1] = static_cast<uint32_t>(sub_1d.stride(0));
  meta[2] = static_cast<uint32_t>(mr_1d.offset);
  meta[3] = static_cast<uint32_t>(sub_1d.data_handle() - buf);
  meta[4] = static_cast<uint32_t>(sub_0d.size());
  meta[5] = static_cast<uint32_t>(mr_0d.offset);
  meta[6] = static_cast<uint32_t>(sub_0d.data_handle() - buf);

  for (size_t i = 0; i < sub_1d.extent(0); ++i) {
    uint32_t* p = &sub_1d.accessor().access(sub_1d.data_handle(), sub_1d.mapping()(i));
    *p += 0x00100000u;
    meta[7 + i] = static_cast<uint32_t>(p - buf);
  }
  uint32_t* p0 = &sub_0d.accessor().access(sub_0d.data_handle(), sub_0d.mapping()());
#ifdef FAULT_WRONG_OFFSET
  *(p0 + 1) += 0x00200000u;
  meta[5] += 1u;
  meta[6] += 1u;
  meta[9] = static_cast<uint32_t>((p0 + 1) - buf);
#else
  *p0 += 0x00200000u;
  meta[9] = static_cast<uint32_t>(p0 - buf);
#endif
}

}  // namespace

#ifndef __CUDACC__
int main() {
  uint32_t out[kOutWords]{};
  run_stride_rank_reduction(out);
  if (std::fwrite(out, sizeof(uint32_t), kOutWords, stdout) != kOutWords) {
    return 1;
  }
  return 0;
}
#endif
