// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/optional> swap engaged-to-empty replay cases:
// exact payload transfer, move/dtor/ADL-swap lifetime counts, noexcept traits, and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef __CUDACC__
#define CUDA_EMU_OPTSWP_HD __host__ __device__
#else
#define CUDA_EMU_OPTSWP_HD
#endif

namespace optional_swap_empty_checks {

struct Log {
  uint32_t ctors = 0;
  uint32_t move_ctors = 0;
  uint32_t dtors = 0;
  uint32_t adl_swaps = 0;
  int32_t live = 0;
  uint32_t last_dtor_id = 0;
};

struct Payload {
  Log* log;
  uint32_t id;
  uint32_t tag;

  CUDA_EMU_OPTSWP_HD explicit Payload(Log* l, uint32_t i, uint32_t t) noexcept : log(l), id(i), tag(t) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTSWP_HD Payload(const Payload& o) noexcept : log(o.log), id(o.id), tag(o.tag) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTSWP_HD Payload(Payload&& o) noexcept : log(o.log), id(o.id), tag(o.tag) {
    o.id = 99u;
    o.tag = 0u;
    if (log) {
      ++log->move_ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTSWP_HD Payload& operator=(const Payload& o) noexcept {
    log = o.log;
    id = o.id;
    tag = o.tag;
    return *this;
  }
  CUDA_EMU_OPTSWP_HD Payload& operator=(Payload&& o) noexcept {
    log = o.log;
    id = o.id;
    tag = o.tag;
    o.id = 99u;
    o.tag = 0u;
    return *this;
  }
  CUDA_EMU_OPTSWP_HD ~Payload() noexcept {
    if (log) {
      ++log->dtors;
      --log->live;
      log->last_dtor_id = id;
    }
  }
  CUDA_EMU_OPTSWP_HD friend void swap(Payload& x, Payload& y) noexcept {
    Log* tl = x.log; x.log = y.log; y.log = tl;
    uint32_t ti = x.id; x.id = y.id; y.id = ti;
    uint32_t tt = x.tag; x.tag = y.tag; y.tag = tt;
    if (x.log) ++x.log->adl_swaps;
  }
};

struct MoveOnlyPayload {
  Log* log;
  uint32_t id;

  CUDA_EMU_OPTSWP_HD explicit MoveOnlyPayload(Log* l, uint32_t i) noexcept : log(l), id(i) {
    if (log) {
      ++log->ctors;
      ++log->live;
    }
  }
  MoveOnlyPayload(const MoveOnlyPayload&) = delete;
  MoveOnlyPayload& operator=(const MoveOnlyPayload&) = delete;
  CUDA_EMU_OPTSWP_HD MoveOnlyPayload(MoveOnlyPayload&& o) noexcept : log(o.log), id(o.id) {
    o.id = 98u;
    if (log) {
      ++log->move_ctors;
      ++log->live;
    }
  }
  CUDA_EMU_OPTSWP_HD MoveOnlyPayload& operator=(MoveOnlyPayload&& o) noexcept {
    log = o.log;
    id = o.id;
    o.id = 98u;
    return *this;
  }
  CUDA_EMU_OPTSWP_HD ~MoveOnlyPayload() noexcept {
    if (log) {
      ++log->dtors;
      --log->live;
      log->last_dtor_id = id;
    }
  }
  CUDA_EMU_OPTSWP_HD friend void swap(MoveOnlyPayload& x, MoveOnlyPayload& y) noexcept {
    Log* tl = x.log; x.log = y.log; y.log = tl;
    uint32_t ti = x.id; x.id = y.id; y.id = ti;
    if (x.log) ++x.log->adl_swaps;
  }
};

struct ThrowingSwapPayload {
  int32_t v;
  CUDA_EMU_OPTSWP_HD explicit ThrowingSwapPayload(int32_t x) noexcept : v(x) {}
  CUDA_EMU_OPTSWP_HD ThrowingSwapPayload(ThrowingSwapPayload&& o) noexcept(false) : v(o.v) {}
  CUDA_EMU_OPTSWP_HD ThrowingSwapPayload& operator=(ThrowingSwapPayload&& o) noexcept(false) { v = o.v; return *this; }
  CUDA_EMU_OPTSWP_HD friend void swap(ThrowingSwapPayload& a, ThrowingSwapPayload& b) noexcept(false) {
    int32_t t = a.v; a.v = b.v; b.v = t;
  }
};

struct NonMovable {
  int32_t v;
  CUDA_EMU_OPTSWP_HD explicit NonMovable(int32_t x) noexcept : v(x) {}
  NonMovable(const NonMovable&) = delete;
  NonMovable(NonMovable&&) = delete;
};

using OptP = cuda::std::optional<Payload>;
using OptM = cuda::std::optional<MoveOnlyPayload>;
using OptThrow = cuda::std::optional<ThrowingSwapPayload>;
using OptNM = cuda::std::optional<NonMovable>;
using OptNested = cuda::std::optional<OptP>;

// 1. Exact noexcept and swappability traits:
static_assert(cuda::std::is_swappable_v<OptP>);
static_assert(cuda::std::is_nothrow_swappable_v<OptP>);
static_assert(cuda::std::is_swappable_v<OptM>);
static_assert(cuda::std::is_nothrow_swappable_v<OptM>);
static_assert(cuda::std::is_swappable_v<OptThrow>);
static_assert(!cuda::std::is_nothrow_swappable_v<OptThrow>);
static_assert(!cuda::std::is_swappable_v<OptNM>);
static_assert(noexcept(cuda::std::declval<OptP&>().swap(cuda::std::declval<OptP&>())));
static_assert(noexcept(cuda::std::swap(cuda::std::declval<OptP&>(), cuda::std::declval<OptP&>())));
static_assert(!noexcept(cuda::std::declval<OptThrow&>().swap(cuda::std::declval<OptThrow&>())));

// 2. Negative compile-time controls:
#ifdef CUDA_EMU_OPTSWP_FAULT_CONST
CUDA_EMU_OPTSWP_HD inline void bad_swap_const(const OptP& a, OptP& b) { a.swap(b); }
#endif

#ifdef CUDA_EMU_OPTSWP_FAULT_NONMOVABLE
CUDA_EMU_OPTSWP_HD inline void bad_swap_nonmovable(OptNM& a, OptNM& b) { cuda::std::swap(a, b); }
#endif

#ifdef CUDA_EMU_OPTSWP_FAULT_MISMATCH
CUDA_EMU_OPTSWP_HD inline void bad_swap_mismatch(OptP& a, OptM& b) { a.swap(b); }
#endif

CUDA_EMU_OPTSWP_HD inline uint64_t pack_state(bool ea, bool eb, uint32_t payload, uint32_t moves, uint32_t dtors, uint32_t adl, int32_t live) noexcept {
  return (ea ? 100000000ull : 0ull) + (eb ? 10000000ull : 0ull) + static_cast<uint64_t>(payload) * 10000ull +
         static_cast<uint64_t>(moves) * 1000ull + static_cast<uint64_t>(dtors) * 100ull +
         static_cast<uint64_t>(adl) * 10ull + static_cast<uint64_t>(live);
}

CUDA_EMU_OPTSWP_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: engaged_to_empty_member_swap (0..7)
    case 0: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 11u, 101u};
      OptP b{};
#ifndef CUDA_EMU_OPTSWP_FAULT_WRONG_SIDE
      a.swap(b);
#endif
      uint32_t p = b.has_value() ? (b->id * 10u + (b->tag % 10u)) : (a.has_value() ? (a->id * 10u + (a->tag % 10u)) : 0u);
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 1: {
      Log log{};
      OptP a{};
      OptP b{cuda::std::in_place, &log, 22u, 202u};
      a.swap(b);
      uint32_t p = a.has_value() ? (a->id * 10u + (a->tag % 10u)) : 0u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 2: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 33u, 303u};
      OptP b{};
      a.swap(b);
      a.swap(b);
      uint32_t p = a.has_value() ? (a->id * 10u + (a->tag % 10u)) : 0u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 3: {
      Log log{};
      {
        OptP a{cuda::std::in_place, &log, 13u, 103u};
        OptP b{};
        a.swap(b);
      }
      return static_cast<uint64_t>(log.ctors) * 1000ull + log.move_ctors * 100ull + log.dtors * 10ull +
             static_cast<uint64_t>(log.live);
    }
    case 4: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 0u, 0u};
      OptP b{};
      a.swap(b);
      uint32_t p = b.has_value() ? (b->id + b->tag) : 999u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 5: {
      Log log{};
      OptP a{};
      OptP b{};
      a.swap(b);
      return pack_state(a.has_value(), b.has_value(), 0u, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 6: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 44u, 404u};
      a.swap(a);
      uint32_t p = a.has_value() ? (a->id * 10u + (a->tag % 10u)) : 0u;
      return pack_state(a.has_value(), false, p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 7: {
      Log log{};
      OptP e{};
      e.swap(e);
      return pack_state(e.has_value(), false, 0u, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }

    // Group 1: nonmember_and_adl_swap (8..15)
    case 8: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 51u, 501u};
      OptP b{};
      cuda::std::swap(a, b);
      uint32_t p = b.has_value() ? (b->id * 10u + (b->tag % 10u)) : 0u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 9: {
      Log log{};
      OptP a{};
      OptP b{cuda::std::in_place, &log, 52u, 502u};
      cuda::std::swap(a, b);
      uint32_t p = a.has_value() ? (a->id * 10u + (a->tag % 10u)) : 0u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 10: {
      Log log{};
      OptP a{};
      OptP b{};
      cuda::std::swap(a, b);
      return pack_state(a.has_value(), b.has_value(), 0u, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 11: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 10u, 1u};
      OptP b{cuda::std::in_place, &log, 20u, 2u};
      cuda::std::swap(a, b);
      uint32_t p = a->id * 10u + b->id / 10u;
      return pack_state(a.has_value(), b.has_value(), p, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 12: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 61u, 601u};
      OptP b{};
      using cuda::std::swap;
      swap(a, b);
      return static_cast<uint64_t>(log.last_dtor_id) * 1000ull + (b.has_value() ? b->id : 0u) * 10ull +
             (a.has_value() ? 1ull : 0ull);
    }
    case 13: {
      Log log{};
      OptP a{};
      OptP b{cuda::std::in_place, &log, 62u, 602u};
      using cuda::std::swap;
      swap(a, b);
      return static_cast<uint64_t>(log.last_dtor_id) * 1000ull + (a.has_value() ? a->id : 0u) * 10ull +
             (b.has_value() ? 1ull : 0ull);
    }
    case 14: {
      Log log{};
      {
        OptP a{};
        OptP b{cuda::std::in_place, &log, 63u, 603u};
        cuda::std::swap(a, b);
      }
      return static_cast<uint64_t>(log.last_dtor_id) * 1000ull + log.dtors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 15: {
      Log log{};
      OptP a{cuda::std::in_place, &log, 64u, 604u};
      OptP b{};
      cuda::std::swap(a, b);
      cuda::std::swap(a, b);
      cuda::std::swap(a, b);
      return pack_state(a.has_value(), b.has_value(), b->id, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }

    // Group 2: move_only_and_chained_swaps (16..23)
    case 16: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 71u};
      OptM b{};
      a.swap(b);
      return pack_state(a.has_value(), b.has_value(), b->id, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 17: {
      Log log{};
      OptM a{};
      OptM b{cuda::std::in_place, &log, 72u};
      a.swap(b);
      return pack_state(a.has_value(), b.has_value(), a->id, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 18: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 73u};
      OptM b{};
      OptM c{};
      a.swap(b);
      b.swap(c);
      return (a.has_value() ? 100000000ull : 0ull) + (b.has_value() ? 10000000ull : 0ull) +
             (c.has_value() ? 1000000ull : 0ull) + static_cast<uint64_t>(c->id) * 1000ull +
             log.move_ctors * 100ull + log.dtors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 19: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 74u};
      OptM b{cuda::std::in_place, &log, 75u};
      cuda::std::swap(a, b);
      return pack_state(a.has_value(), b.has_value(), a->id * 10u + (b->id % 10u), log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 20: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 76u};
      OptM b{};
      a.swap(b);
      a.emplace(&log, 77u);
      a.swap(b);
      return pack_state(a.has_value(), b.has_value(), a->id * 10u + (b->id % 10u), log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 21: {
      Log log{};
      {
        OptM a{cuda::std::in_place, &log, 78u};
        OptM b{};
        a.swap(b);
      }
      return static_cast<uint64_t>(log.move_ctors) * 1000ull + log.dtors * 100ull + log.last_dtor_id * 10ull +
             static_cast<uint64_t>(log.live);
    }
    case 22: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 79u};
      OptM b{};
      a.swap(b);
      uint32_t d_after_swap = log.dtors;
      a.reset();
      return static_cast<uint64_t>(d_after_swap) * 100ull + log.dtors * 10ull + static_cast<uint64_t>(log.live);
    }
    case 23: {
      Log log{};
      OptM a{cuda::std::in_place, &log, 80u};
      OptM b{};
      cuda::std::swap(a, b);
      return static_cast<uint64_t>(log.last_dtor_id) * 100ull + b->id;
    }

    // Group 3: noexcept_traits_and_nested_swap (24..31)
    case 24: {
      Log log{};
      OptNested a{cuda::std::in_place, cuda::std::in_place, &log, 81u, 801u};
      OptNested b{};
      a.swap(b);
      return pack_state(a.has_value(), b.has_value() && b->has_value(), (*b)->id, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 25: {
      Log log{};
      OptNested a{cuda::std::in_place};
      OptNested b{};
      a.swap(b);
      return (a.has_value() ? 1000ull : 0ull) + (b.has_value() ? 100ull : 0ull) +
             (b.has_value() && b->has_value() ? 10ull : 0ull) + log.dtors;
    }
    case 26: {
      Log log{};
      OptNested a{cuda::std::in_place, cuda::std::in_place, &log, 82u, 802u};
      OptNested b{cuda::std::in_place};
      a->swap(*b);
      return pack_state(a->has_value(), b->has_value(), (*b)->id, log.move_ctors, log.dtors, log.adl_swaps, log.live);
    }
    case 27: {
      OptThrow a{cuda::std::in_place, 83};
      OptThrow b{};
      a.swap(b);
      return (a.has_value() ? 1000ull : 0ull) + (b.has_value() ? 100ull : 0ull) + static_cast<uint64_t>(b->v);
    }
    case 28: {
      OptThrow a{};
      OptThrow b{cuda::std::in_place, 84};
      cuda::std::swap(a, b);
      return (a.has_value() ? 1000ull : 0ull) + (b.has_value() ? 100ull : 0ull) + static_cast<uint64_t>(a->v);
    }
    case 29: {
      cuda::std::optional<int32_t> a{91};
      cuda::std::optional<int32_t> b{};
      a.swap(b);
      return (a.has_value() ? 1000ull : 0ull) + (b.has_value() ? 100ull : 0ull) + static_cast<uint64_t>(*b);
    }
    case 30: {
      cuda::std::optional<int32_t> a{0};
      cuda::std::optional<int32_t> b{};
      cuda::std::swap(a, b);
      return (a.has_value() ? 1000ull : 0ull) + (b.has_value() ? 100ull : 0ull) + static_cast<uint64_t>(b.value_or(9));
    }
    case 31: {
      return (cuda::std::is_nothrow_swappable_v<OptP> ? 1000ull : 0ull) +
             (cuda::std::is_nothrow_swappable_v<OptM> ? 100ull : 0ull) +
             (!cuda::std::is_nothrow_swappable_v<OptThrow> ? 10ull : 0ull) +
             (!cuda::std::is_swappable_v<OptNM> ? 1ull : 0ull);
    }
  }
  return 0;
}

}  // namespace optional_swap_empty_checks
