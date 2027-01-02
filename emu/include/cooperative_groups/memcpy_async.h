// SPDX-License-Identifier: Apache-2.0
#pragma once

// Group memcpy_async, wait and wait_prior (also the deprecated forms with a pipeline object) over the emulator's pipeline
// primitives. The copy follows CUDA 13.5's partition of the bytes: an
// inline (synchronous) part where the alignment or the memory spaces do not
// allow cp.async, and 4-, 8- or 16-byte cp.async segments for the rest.
// As in CUDA, a 4-, 8- or 16-byte alignment hint copies only whole
// segments; any remainder smaller than the hint is not copied, and a byte
// copy between two odd addresses whose difference is 2 mod 4 stops where
// the device traps on a misaligned address.

#include <cooperative_groups.h>
#include <cuda_pipeline.h>
#include <cuda_pipeline_primitives.h>

#include <algorithm>
#include <type_traits>

namespace cooperative_groups {
namespace details {
template <class G>
inline constexpr bool async_copy_group = std::is_same_v<G, thread_block> || std::is_same_v<G, coalesced_group>;
template <unsigned N, class P>
inline constexpr bool async_copy_group<thread_block_tile<N, P>> = true;
template <class G>
inline constexpr bool async_copy_tile = false;
template <unsigned N, class P>
inline constexpr bool async_copy_tile<thread_block_tile<N, P>> = (N != 1);

template <unsigned N>
struct copy_segment;
template <>
struct alignas(4) copy_segment<1> { int word[1]; };
template <>
struct alignas(8) copy_segment<2> { int word[2]; };
template <>
struct alignas(16) copy_segment<4> { int word[4]; };

template <class G, class T>
void inline_copy(const G& group, T* dst, const T* src, size_t count) {
  const unsigned rank = unsigned(group.thread_rank());
  const unsigned stride = unsigned(group.size());
  for (size_t i = rank; i < count; i += stride) dst[i] = src[i];
}

template <class G, class T>
void accelerated_copy(const G& group, T* dst, const T* src, size_t count) {
  static_assert(async_copy_group<G>, "memcpy_async supports thread_block, thread_block_tile and coalesced_group");
  if constexpr (async_copy_tile<G>) {
    if (count == 0) return;
  }
  // cp.async needs a shared destination and a global source; anything else
  // is an inline copy, as __isShared/__isGlobal decide in CUDA.
  const bool shared = emu::in_block(dst);
  const bool global = emu::in_parameter(src) || (!emu::in_local(src) && !emu::in_block(src) && !emu::in_constant(src));
  if (!shared || !global) return inline_copy(group, dst, src, count);
  const unsigned stride = unsigned(group.size());
  const unsigned rank = unsigned(group.thread_rank());
  if constexpr (async_copy_tile<G>) {
    // Whole rounds of the tile, then the remainder; lanes past it repeat
    // the last element, as in CUDA.
    const unsigned below = stride - 1;
    const unsigned rest = below & unsigned(count);
    const unsigned last = std::min(rank, rest - 1);
    const size_t whole = count & ~size_t(below);
    for (size_t i = 0; i < whole; i += stride) __pipeline_memcpy_async(dst + rank + i, src + rank + i, sizeof(T));
    if (rest) __pipeline_memcpy_async(dst + whole + last, src + whole + last, sizeof(T));
  } else {
    for (size_t i = rank; i < count; i += stride) __pipeline_memcpy_async(dst + i, src + i, sizeof(T));
  }
}

template <unsigned Min, unsigned Max>
uint32_t best_alignment(const void* dst, const void* src) {
  const uint32_t diff = (uint32_t(reinterpret_cast<uintptr_t>(src)) ^ uint32_t(reinterpret_cast<uintptr_t>(dst))) & (Max - 1);
  uint32_t out = Max;
  for (uint32_t a = Max >> 1; a >= Min; a >>= 1)
    if (a & diff) out = a;
  return out;
}

template <class S, class G>
void copy_like(const G& group, void* dst_, const void* src_, size_t count) {
  const char* src = static_cast<const char*>(src_);
  char* dst = static_cast<char*>(dst_);
  constexpr uint32_t target = uint32_t(alignof(S));
  const uint32_t base = uint32_t(reinterpret_cast<uintptr_t>(src));
  const uint32_t head = (~base + 1) & (target - 1);
  inline_copy(group, dst, src, head);
  count -= head;
  src += head;
  dst += head;
  size_t segments = count / sizeof(S);
  accelerated_copy(group, reinterpret_cast<S*>(dst), reinterpret_cast<const S*>(src), segments);
  segments *= sizeof(S);
  inline_copy(group, dst + segments, src + segments, count - segments);
}

template <size_t Hint, class G>
void aligned_copy(const G& group, void* dst, const void* src, size_t count) {
  static_assert(!(Hint & (Hint - 1)), "Known static alignment dispatch must be a power of 2");
  if constexpr (Hint == 4 || Hint == 8 || Hint == 16) {
    using S = copy_segment<unsigned(Hint / 4)>;
    accelerated_copy(group, static_cast<S*>(dst), static_cast<const S*>(src), count / sizeof(S));
  } else {
    uint32_t a = best_alignment<unsigned(Hint), 16>(dst, src);
    a = count < a ? uint32_t(Hint) : a;
    switch (a) {
      default:
      case 1: return inline_copy(group, static_cast<char*>(dst), static_cast<const char*>(src), count);
      case 2:
        // CUDA picks 2-byte units from the relative alignment only; with two
        // odd addresses the device traps on a misaligned address.
        if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 1)
          emu::stop("memcpy_async: misaligned address, CUDA copies 2-byte units between two odd addresses");
        return inline_copy(group, static_cast<short*>(dst), static_cast<const short*>(src), count >> 1);
      case 4: return copy_like<copy_segment<1>>(group, dst, src, count);
      case 8: return copy_like<copy_segment<2>>(group, dst, src, count);
      case 16: return copy_like<copy_segment<4>>(group, dst, src, count);
    }
  }
}

template <class T>
struct size_hint {
  static constexpr bool aligned = false;
};
template <template <size_t> class A, size_t N>
struct size_hint<A<N>> {
  static constexpr bool aligned = true;
  static constexpr size_t value = N;
};

constexpr size_t clamp_hint(size_t h) { return h > 16 ? 16 : h; }
}  // namespace details

// Bytes; the count is an integer or an aligned size such as cuda::aligned_size_t<N>.
template <class G, class T, class Count>
void memcpy_async(const G& group, T* __restrict__ dst, const T* __restrict__ src, const Count& count) {
  using C = std::remove_cv_t<Count>;
  if constexpr (details::size_hint<C>::aligned) {
    details::aligned_copy<details::clamp_hint(details::size_hint<C>::value)>(group, dst, src, size_t(count));
  } else {
    static_assert(std::is_integral_v<C>, "memcpy_async takes an integer or aligned byte count");
    if constexpr (std::is_void_v<T>) {
      details::aligned_copy<1>(group, dst, src, size_t(count));
    } else {
      details::aligned_copy<details::clamp_hint(alignof(T))>(group, dst, src, size_t(count));
    }
  }
  __pipeline_commit();
}

// Elements; the shorter of the two layouts is copied.
template <class G, class T, class DstLayout, class SrcLayout>
void memcpy_async(const G& group, T* __restrict__ dst, const DstLayout& dst_count, const T* __restrict__ src,
                  const SrcLayout& src_count) {
  using D = std::remove_cv_t<DstLayout>;
  constexpr size_t hint = [] {
    if constexpr (details::size_hint<D>::aligned) return details::size_hint<D>::value;
    else return alignof(T);
  }();
  const size_t bytes = std::min(size_t(dst_count), size_t(src_count)) * sizeof(T);
  details::aligned_copy<hint>(group, dst, src, bytes);
  __pipeline_commit();
}

template <unsigned Stage, class G>
void wait_prior(const G& group) {
  __pipeline_wait_prior(Stage);
  group.sync();
}

template <class G>
void wait(const G& group) {
  __pipeline_wait_prior(0);
  group.sync();
}

// The forms with a pipeline object, deprecated in CUDA 13.5: the same copy of elements, committed through the pipeline.
template <class G, class T>
void memcpy_async(G& group, T* dst, size_t dst_count, const T* src, size_t src_count, nvcuda::experimental::pipeline& pipe) {
  details::aligned_copy<alignof(T)>(group, dst, src, std::min(dst_count, src_count) * sizeof(T));
  pipe.commit();
}

template <unsigned Stage, class G>
void wait_prior(G& group, nvcuda::experimental::pipeline& pipe) {
  pipe.wait_prior<Stage>();
  group.sync();
}

template <class G>
void wait(G& group, nvcuda::experimental::pipeline& pipe, size_t stage) {
  pipe.wait(stage);
  group.sync();
}
}  // namespace cooperative_groups
