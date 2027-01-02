// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/optional> move-only value transfer, engaged-to-empty transitions, and engagement controls.
#pragma once

#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef __CUDACC__
#define CUDA_EMU_OPTM_HD __host__ __device__
#else
#define CUDA_EMU_OPTM_HD
#endif

namespace optional_move_checks {

struct Counters {
  uint32_t ctors = 0;
  uint32_t move_ctors = 0;
  uint32_t move_assigns = 0;
  uint32_t dtors = 0;
  int32_t live = 0;
};

struct MoveOnly {
  Counters* c;
  uint32_t v;

  CUDA_EMU_OPTM_HD MoveOnly(Counters* ctr, uint32_t val) noexcept : c(ctr), v(val) {
    ++c->ctors;
    ++c->live;
  }
  MoveOnly(const MoveOnly&) = delete;
  MoveOnly& operator=(const MoveOnly&) = delete;

  CUDA_EMU_OPTM_HD MoveOnly(MoveOnly&& o) noexcept : c(o.c), v(o.v) {
    o.v = 0u;
    ++c->move_ctors;
    ++c->live;
  }
  CUDA_EMU_OPTM_HD MoveOnly& operator=(MoveOnly&& o) noexcept {
    if (this != &o) {
      c = o.c;
      v = o.v;
      o.v = 0u;
      ++c->move_assigns;
    }
    return *this;
  }
  CUDA_EMU_OPTM_HD ~MoveOnly() noexcept {
    ++c->dtors;
    --c->live;
  }
};

using OptM = cuda::std::optional<MoveOnly>;

// 1. Exact compile-time move-only optional trait & observer signatures:
static_assert(cuda::std::is_move_constructible_v<OptM>);
static_assert(cuda::std::is_move_assignable_v<OptM>);
static_assert(!cuda::std::is_copy_constructible_v<OptM>);
static_assert(!cuda::std::is_copy_assignable_v<OptM>);
static_assert(cuda::std::is_swappable_v<OptM>);
static_assert(cuda::std::is_same_v<decltype(*cuda::std::declval<OptM&&>()), MoveOnly&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptM&&>().value()), MoveOnly&&>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptM&&>().value_or(cuda::std::declval<MoveOnly>())), MoveOnly>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptM&>().emplace(cuda::std::declval<Counters*>(), 1u)), MoveOnly&>);

// 2. Deliberately invalid copy / lvalue-value_or compile-time controls:
#ifdef CUDA_EMU_OPTM_FAULT_COPY_CTOR
CUDA_EMU_OPTM_HD inline OptM bad_copy_opt(const OptM& o) { return OptM(o); }
#endif

#ifdef CUDA_EMU_OPTM_FAULT_COPY_ASSIGN
CUDA_EMU_OPTM_HD inline void bad_copy_assign_opt(OptM& dst, const OptM& src) { dst = src; }
#endif

#ifdef CUDA_EMU_OPTM_FAULT_LVALUE_VALUE_OR
CUDA_EMU_OPTM_HD inline MoveOnly bad_lvalue_value_or(const OptM& o, Counters* c) { return o.value_or(MoveOnly(c, 9u)); }
#endif

CUDA_EMU_OPTM_HD inline uint64_t eval_case(int idx) noexcept {
  Counters c{};
  switch (idx) {
    // Group 0: move_only_transfer (0..7)
    case 0: {
      OptM a(cuda::std::in_place, &c, 42u);
      OptM b(cuda::std::move(a));
      return (b.has_value() ? 100000ull : 0ull) + (a.has_value() ? 10000ull : 0ull) +
             b->v * 100ull + a->v * 10ull + c.move_ctors;
    }
    case 1: {
      OptM a{};
      OptM b(cuda::std::move(a));
      return (a.has_value() ? 100ull : 0ull) + (b.has_value() ? 10ull : 0ull) + c.move_ctors + c.dtors;
    }
    case 2: {
      OptM a(cuda::std::in_place, &c, 10u);
      OptM b(cuda::std::in_place, &c, 77u);
      a = cuda::std::move(b);
      return a->v * 1000ull + b->v * 100ull + c.move_assigns * 10ull + c.dtors;
    }
    case 3: {
      OptM a{};
      OptM b(cuda::std::in_place, &c, 55u);
      a = cuda::std::move(b);
      return (a.has_value() ? 10000ull : 0ull) + (b.has_value() ? 1000ull : 0ull) +
             a->v * 10ull + c.move_ctors;
    }
    case 4: {
      OptM a{};
      OptM b{};
      a = cuda::std::move(b);
      return (!a.has_value() && !b.has_value() ? 1ull : 0ull) + (c.ctors + c.move_ctors + c.move_assigns + c.dtors) * 10ull;
    }
    case 5: {
      MoveOnly m(&c, 63u);
      OptM a(cuda::std::move(m));
      return a->v * 100ull + m.v * 10ull + c.move_ctors;
    }
    case 6: {
      OptM a(cuda::std::in_place, &c, 12u);
      a = MoveOnly(&c, 88u);
      return a->v * 100ull + c.move_assigns * 10ull + c.dtors;
    }
    case 7: {
      OptM a{};
      a = MoveOnly(&c, 91u);
      return a->v * 100ull + c.move_ctors * 10ull + c.dtors;
    }

    // Group 1: engaged_to_empty (8..15)
    case 8: {
      OptM a(cuda::std::in_place, &c, 33u);
      const bool before = a.has_value();
#ifdef CUDA_EMU_OPTM_FAULT_WRONG_ENGAGEMENT
      // Deliberate fault: fail to transition engaged -> empty.
#else
      a = OptM{};
#endif
      return (before ? 1000ull : 0ull) + (a.has_value() ? 100ull : 0ull) +
             c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 9: {
      OptM a(cuda::std::in_place, &c, 44u);
      a.reset();
      a.reset();
      return (a.has_value() ? 100ull : 0ull) + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 10: {
      OptM a(cuda::std::in_place, &c, 55u);
      a = cuda::std::nullopt;
      return (a.has_value() ? 100ull : 0ull) + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 11: {
      OptM a(cuda::std::in_place, &c, 66u);
      a = {};
      return (a.has_value() ? 100ull : 0ull) + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 12: {
      OptM a(cuda::std::in_place, &c, 77u);
      OptM empty{};
      a = cuda::std::move(empty);
      return (a.has_value() ? 100ull : 0ull) + (empty.has_value() ? 10ull : 0ull) +
             c.dtors * 1000ull + static_cast<uint64_t>(c.live);
    }
    case 13: {
      {
        OptM a(cuda::std::in_place, &c, 11u);
        a.reset();
        a.emplace(&c, 22u);
        a = cuda::std::nullopt;
      }
      return c.ctors * 100ull + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 14: {
      {
        OptM a(cuda::std::in_place, &c, 15u);
        OptM b(cuda::std::move(a));
        a.reset();
        b.reset();
      }
      return c.ctors * 1000ull + c.move_ctors * 100ull + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 15: {
      OptM empty{};
      empty.reset();
      empty = cuda::std::nullopt;
      empty = {};
      return (!empty.has_value() ? 1ull : 0ull) + (c.ctors + c.dtors) * 10ull;
    }

    // Group 2: swap_and_value_or (16..23)
    case 16: {
      OptM a(cuda::std::in_place, &c, 14u);
      OptM b(cuda::std::in_place, &c, 28u);
      a.swap(b);
      return a->v * 100ull + b->v;
    }
    case 17: {
      OptM a(cuda::std::in_place, &c, 35u);
      OptM b{};
      a.swap(b);
      return (a.has_value() ? 10000ull : 0ull) + (b.has_value() ? 1000ull : 0ull) +
             b->v * 10ull + c.dtors;
    }
    case 18: {
      OptM a{};
      OptM b(cuda::std::in_place, &c, 49u);
      a.swap(b);
      return (a.has_value() ? 10000ull : 0ull) + (b.has_value() ? 1000ull : 0ull) +
             a->v * 10ull + c.dtors;
    }
    case 19: {
      OptM a{};
      OptM b{};
      a.swap(b);
      return (!a.has_value() && !b.has_value() ? 1ull : 0ull) + (c.ctors + c.move_ctors + c.dtors) * 10ull;
    }
    case 20: {
      OptM a(cuda::std::in_place, &c, 64u);
      MoveOnly res = cuda::std::move(a).value_or(MoveOnly(&c, 99u));
      return res.v * 100ull + (a.has_value() ? 10ull : 0ull) + a->v;
    }
    case 21: {
      OptM a{};
      MoveOnly res = cuda::std::move(a).value_or(MoveOnly(&c, 99u));
      return res.v * 100ull + (a.has_value() ? 10ull : 0ull) + c.move_ctors;
    }
    case 22: {
      OptM a(cuda::std::in_place, &c, 73u);
      MoveOnly extracted = *cuda::std::move(a);
      return extracted.v * 100ull + (a.has_value() ? 10ull : 0ull) + a->v;
    }
    case 23: {
      OptM a(cuda::std::in_place, &c, 82u);
      MoveOnly extracted = cuda::std::move(a).value();
      return extracted.v * 100ull + (a.has_value() ? 10ull : 0ull) + a->v;
    }

    // Group 3: monadic_and_emplace (24..31)
    case 24: {
      OptM a = cuda::std::make_optional<MoveOnly>(&c, 27u);
      return a->v * 100ull + c.ctors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 25: {
      OptM a(cuda::std::in_place, &c, 19u);
      MoveOnly& ref = a.emplace(&c, 38u);
      return ref.v * 1000ull + c.ctors * 100ull + c.dtors * 10ull + static_cast<uint64_t>(c.live);
    }
    case 26: {
      OptM a(cuda::std::in_place, &c, 25u);
      auto b = cuda::std::move(a).transform([](MoveOnly&& m) noexcept { return m.v * 3u; });
      return (b.has_value() ? 1000ull : 0ull) + *b;
    }
    case 27: {
      OptM a{};
      auto b = cuda::std::move(a).transform([](MoveOnly&& m) noexcept { return m.v * 3u; });
      return b.has_value() ? 999ull : 42ull;
    }
    case 28: {
      OptM a(cuda::std::in_place, &c, 17u);
      auto b = cuda::std::move(a).and_then([](MoveOnly&&) noexcept -> OptM { return cuda::std::nullopt; });
      return (b.has_value() ? 100ull : 0ull) + (a.has_value() ? 10ull : 0ull);
    }
    case 29: {
      OptM a(cuda::std::in_place, &c, 21u);
      auto b = cuda::std::move(a).and_then([&c](MoveOnly&& m) noexcept {
        return OptM(cuda::std::in_place, &c, m.v + 5u);
      });
      return (b.has_value() ? 1000ull : 0ull) + b->v;
    }
    case 30: {
      OptM a{};
      auto b = cuda::std::move(a).or_else([&c]() noexcept { return OptM(cuda::std::in_place, &c, 61u); });
      return (b.has_value() ? 1000ull : 0ull) + b->v;
    }
    case 31: {
      OptM a(cuda::std::in_place, &c, 53u);
      auto b = cuda::std::move(a).or_else([&c]() noexcept { return OptM(cuda::std::in_place, &c, 99u); });
      return (b.has_value() ? 1000ull : 0ull) + b->v;
    }
  }
  return 0;
}

}  // namespace optional_move_checks
