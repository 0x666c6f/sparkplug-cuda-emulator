// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/span> zero-length, one-past-end subspan replay cases and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_SPANES_HD __host__ __device__
#else
#define CUDA_EMU_SPANES_HD
#endif

namespace span_empty_subspan_checks {

struct alignas(8) Item {
  uint32_t id;
  uint32_t val;
};
static_assert(sizeof(Item) == 8);

using Span6 = cuda::std::span<Item, 6>;
using CSpan6 = cuda::std::span<const Item, 6>;
using Span0 = cuda::std::span<Item, 0>;
using CSpan0 = cuda::std::span<const Item, 0>;
using SpanD = cuda::std::span<Item>;
using CSpanD = cuda::std::span<const Item>;
using SpanI8 = cuda::std::span<int32_t, 8>;
using CSpanI8 = cuda::std::span<const int32_t, 8>;

// 1. Exact one-past-end return types for static-extent spans:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6, 0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6, cuda::std::dynamic_extent>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan(6)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan(6, 0)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpan6>().subspan<6>()), CSpan0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpan6>().subspan<6, 0>()), CSpan0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpan6>().subspan(6)), CSpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpan6>().subspan(6, 0)), CSpanD>);

// 2. Exact one-past-end return types for dynamic-extent spans:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan<6>()), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan<6, 0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan(6)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<SpanD>().subspan(6, 0)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpanD>().subspan<6>()), CSpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<CSpanD>().subspan<6, 0>()), CSpan0>);

// 3. Chained empty and constness traits:
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6>().subspan<0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6>().subspan<0, 0>()), Span0>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Span6>().subspan<6>().subspan(0, 0)), SpanD>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::as_bytes(cuda::std::declval<CSpan6>().subspan<6>())),
                                   cuda::std::span<const cuda::std::byte, 0>>);
static_assert(cuda::std::is_convertible_v<Span0, CSpan0>);
static_assert(cuda::std::is_convertible_v<Span0, CSpanD>);
static_assert(!cuda::std::is_convertible_v<CSpan0, Span0>);
static_assert(!cuda::std::is_convertible_v<CSpanD, SpanD>);

// 4. Negative compile-time controls:
#ifdef CUDA_EMU_SPANES_FAULT_OFFSET_OOB
inline auto bad_past_end_offset(Span6 s) { return s.subspan<7>(); }
#endif

#ifdef CUDA_EMU_SPANES_FAULT_NONZERO_COUNT
inline auto bad_past_end_count(Span6 s) { return s.subspan<6, 1>(); }
#endif

#ifdef CUDA_EMU_SPANES_FAULT_DROP_CONST
inline Span0 bad_drop_const_empty(CSpan6 s) { return s.subspan<6>(); }
#endif

template <class T, size_t E, class BaseT>
CUDA_EMU_SPANES_HD inline uint64_t pack_empty(cuda::std::span<T, E> z, const BaseT* base) noexcept {
  const uint64_t ext_tag = (E == 0) ? 1ull : 2ull;
  const uint64_t off = static_cast<uint64_t>(z.data() - base);
  const uint64_t ok_iter =
      (z.data() != nullptr && z.begin() == z.end() && z.rbegin() == z.rend() && (z.end() - z.begin()) == 0) ? 1ull
                                                                                                            : 0ull;
  return ext_tag * 1000000ull + off * 10000ull + z.size() * 1000ull + z.size_bytes() * 100ull +
         (z.empty() ? 10ull : 0ull) + ok_iter;
}

CUDA_EMU_SPANES_HD inline uint64_t eval_case(int idx) noexcept {
  Item buf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  const Item cbuf[6] = {{1, 10}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}};
  int32_t ibuf[8] = {10, 20, 30, 40, 50, 60, 70, 80};
  const int32_t cibuf[8] = {10, 20, 30, 40, 50, 60, 70, 80};

  Span6 s6{buf};
  CSpan6 cs6{cbuf};
  SpanD sd{buf, 6};
  CSpanD csd{cbuf, 6};
  SpanI8 si8{ibuf};
  CSpanI8 csi8{cibuf};

  switch (idx) {
    // Group 0: static_one_past_end (0..7)
    case 0: {
#ifdef CUDA_EMU_SPANES_FAULT_WRONG_OFFSET
      auto z = s6.subspan<5, 0>();  // deliberate fault: offset 5 instead of one-past-end offset 6
#else
      auto z = s6.subspan<6>();
#endif
      return pack_empty(z, buf);
    }
    case 1: return pack_empty(s6.subspan<6, 0>(), buf);
    case 2: return pack_empty(s6.subspan<6, cuda::std::dynamic_extent>(), buf);
    case 3: return pack_empty(s6.subspan(6), buf);
    case 4: return pack_empty(s6.subspan(6, 0), buf);
    case 5: return pack_empty(s6.subspan(6, cuda::std::dynamic_extent), buf);
    case 6: return pack_empty(si8.subspan<8>(), ibuf);
    case 7: return pack_empty(si8.subspan(8, 0), ibuf);

    // Group 1: dynamic_one_past_end (8..15)
    case 8:  return pack_empty(sd.subspan<6>(), buf);
    case 9:  return pack_empty(sd.subspan<6, 0>(), buf);
    case 10: return pack_empty(sd.subspan<6, cuda::std::dynamic_extent>(), buf);
    case 11: return pack_empty(sd.subspan(6), buf);
    case 12: return pack_empty(sd.subspan(6, 0), buf);
    case 13: return pack_empty(sd.subspan(6, cuda::std::dynamic_extent), buf);
    case 14: return pack_empty(cuda::std::span<int32_t>{ibuf, 8}.subspan<8, 0>(), ibuf);
    case 15: return pack_empty(cuda::std::span<int32_t>{ibuf, 8}.subspan(8), ibuf);

    // Group 2: nonzero_parent_and_chained_empty (16..23)
    case 16: return pack_empty(s6.subspan<1, 4>().subspan<4>(), buf);
    case 17: return pack_empty(s6.subspan<1, 4>().subspan<4, 0>(), buf);
    case 18: return pack_empty(s6.subspan<1, 4>().subspan(4, 0), buf);
    case 19: return pack_empty(sd.subspan(2, 3).subspan<3, 0>(), buf);
    case 20: return pack_empty(sd.subspan(2, 3).subspan(3), buf);
    case 21: return pack_empty(s6.subspan<6>().subspan<0>(), buf);
    case 22: return pack_empty(s6.subspan<6>().subspan<0, 0>().first<0>().last<0>(), buf);
    case 23: return pack_empty(s6.subspan<6>().subspan(0, 0), buf);

    // Group 3: const_and_byte_preservation (24..31)
    case 24: return pack_empty(cs6.subspan<6>(), cbuf);
    case 25: return pack_empty(cs6.subspan<6, 0>(), cbuf);
    case 26: return pack_empty(cs6.subspan(6, 0), cbuf);
    case 27: return pack_empty(csd.subspan<6, 0>(), cbuf);
    case 28: return pack_empty(csd.subspan(6), cbuf);
    case 29: return pack_empty(csi8.subspan<8>(), cibuf);
    case 30: {
      CSpan0 cz = s6.subspan<6>();
      CSpanD cdz = cz;
      return pack_empty(cz, buf) * 10ull + (cdz.data() == buf + 6 && cdz.empty() ? 1ull : 0ull);
    }
    case 31: {
      auto bz = cuda::std::as_bytes(cs6.subspan<6>());
      const auto* base_bytes = reinterpret_cast<const cuda::std::byte*>(cbuf);
      const uint64_t boff = static_cast<uint64_t>(bz.data() - base_bytes);
      return (decltype(bz)::extent == 0 ? 1000000ull : 0ull) + boff * 1000ull +
             (bz.empty() && bz.size_bytes() == 0 ? 10ull : 0ull) +
             (bz.data() == reinterpret_cast<const cuda::std::byte*>(cbuf + 6) ? 1ull : 0ull);
    }
  }
  return 0;
}

}  // namespace span_empty_subspan_checks
