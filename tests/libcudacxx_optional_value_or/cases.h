// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/optional> value_or replay cases:
// distinguishes disengaged optionals from engaged zero payloads and controls.
#pragma once

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef __CUDACC__
#define CUDA_EMU_OPTVOR_HD __host__ __device__
#else
#define CUDA_EMU_OPTVOR_HD
#endif

namespace optional_value_or_checks {

struct Pair {
  uint32_t a;
  uint32_t b;
};

struct Counters {
  uint32_t moves = 0;
  uint32_t destroys = 0;
};

struct MoveOnly {
  Counters* c;
  int32_t v;

  CUDA_EMU_OPTVOR_HD explicit MoveOnly(Counters* ctr, int32_t val) noexcept : c(ctr), v(val) {}
  MoveOnly(const MoveOnly&) = delete;
  MoveOnly& operator=(const MoveOnly&) = delete;
  CUDA_EMU_OPTVOR_HD MoveOnly(MoveOnly&& o) noexcept : c(o.c), v(o.v) {
    o.v = -999;
    if (c) ++c->moves;
  }
  CUDA_EMU_OPTVOR_HD MoveOnly& operator=(MoveOnly&& o) noexcept {
    c = o.c;
    v = o.v;
    o.v = -999;
    if (c) ++c->moves;
    return *this;
  }
  CUDA_EMU_OPTVOR_HD ~MoveOnly() noexcept {
    if (c) ++c->destroys;
  }
};

using OptI32 = cuda::std::optional<int32_t>;
using OptU32 = cuda::std::optional<uint32_t>;
using OptU64 = cuda::std::optional<uint64_t>;
using OptBool = cuda::std::optional<bool>;
using OptPtr = cuda::std::optional<const int32_t*>;
using OptF32 = cuda::std::optional<float>;
using OptF64 = cuda::std::optional<double>;
using OptPair = cuda::std::optional<Pair>;
using OptM = cuda::std::optional<MoveOnly>;

// 1. Exact value_or return types (always prvalue value_type):
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptU32&>().value_or(0u)), uint32_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptU32&&>().value_or(0u)), uint32_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptU64&>().value_or(uint16_t{0})), uint64_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptBool&>().value_or(true)), bool>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptF64&>().value_or(0.0)), double>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptPair&>().value_or(Pair{0u, 0u})), Pair>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<OptM&&>().value_or(cuda::std::declval<MoveOnly>())), MoveOnly>);

// 2. Negative compile-time controls:
#ifdef CUDA_EMU_OPTVOR_FAULT_NONCONVERTIBLE
CUDA_EMU_OPTVOR_HD inline Pair bad_nonconvertible(const OptPair& o) { return o.value_or(42); }
#endif

#ifdef CUDA_EMU_OPTVOR_FAULT_LVALUE_MOVE_ONLY
CUDA_EMU_OPTVOR_HD inline MoveOnly bad_lvalue_move_only(const OptM& o, Counters* c) { return o.value_or(MoveOnly(c, 9)); }
#endif

#ifdef CUDA_EMU_OPTVOR_FAULT_RETURN_REF
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const OptI32&>().value_or(0)), int32_t&>);
#endif

CUDA_EMU_OPTVOR_HD inline uint64_t f64_bits(double d) noexcept {
  uint64_t u = 0;
  __builtin_memcpy(&u, &d, sizeof(u));
  return u;
}

CUDA_EMU_OPTVOR_HD inline uint32_t f32_bits(float f) noexcept {
  uint32_t u = 0;
  __builtin_memcpy(&u, &f, sizeof(u));
  return u;
}

CUDA_EMU_OPTVOR_HD inline uint64_t pack_pair(Pair p) noexcept {
  return (static_cast<uint64_t>(p.a) << 32u) | static_cast<uint64_t>(p.b);
}

CUDA_EMU_OPTVOR_HD inline uint64_t eval_case(int idx) noexcept {
  const int32_t sentinel = 777;

  switch (idx) {
    // Group 0: engaged_zero_vs_disengaged_scalar (0..7)
    case 0: {
#ifdef CUDA_EMU_OPTVOR_FAULT_INVERTED
      OptU32 o{};  // deliberate fault: disengaged instead of engaged zero
#else
      OptU32 o{0u};
#endif
      return static_cast<uint64_t>(o.value_or(42u)) * 10ull + (o.has_value() ? 1ull : 0ull);
    }
    case 1: {
      OptU32 o{};
      return static_cast<uint64_t>(o.value_or(42u)) * 10ull + (o.has_value() ? 1ull : 0ull);
    }
    case 2: {
      OptI32 o{0};
      OptI32 e{cuda::std::nullopt};
      return static_cast<uint64_t>(o.value_or(-7) + 100) * 1000ull + static_cast<uint64_t>(e.value_or(-7) + 100);
    }
    case 3: {
      OptU64 o{0ull};
      return o.value_or(0xCAFEBABEull);
    }
    case 4: {
      OptU64 o{};
      return o.value_or(0xCAFEBABEull);
    }
    case 5: {
      OptBool o{false};
      OptBool e{};
      return (o.value_or(true) ? 100ull : 0ull) + (e.value_or(true) ? 10ull : 0ull) + (o.has_value() ? 1ull : 0ull);
    }
    case 6: {
      OptPtr o{nullptr};
      const int32_t* p = o.value_or(&sentinel);
      return (p == nullptr ? 10ull : 20ull) + (o.has_value() ? 1ull : 0ull);
    }
    case 7: {
      OptPtr e{};
      const int32_t* p = e.value_or(&sentinel);
      return (p == &sentinel ? 10ull : 20ull) + (e.has_value() ? 1ull : 0ull);
    }

    // Group 1: signed_zero_float_and_double (8..15)
    case 8:  return f64_bits(OptF64{+0.0}.value_or(3.5));
    case 9:  return f64_bits(OptF64{-0.0}.value_or(3.5));
    case 10: return f64_bits(OptF64{}.value_or(-0.0));
    case 11: return f64_bits(OptF64{}.value_or(3.5));
    case 12: return static_cast<uint64_t>(f32_bits(OptF32{+0.0f}.value_or(-2.0f)));
    case 13: return static_cast<uint64_t>(f32_bits(OptF32{-0.0f}.value_or(+0.0f)));
    case 14: return static_cast<uint64_t>(f32_bits(OptF32{}.value_or(-2.0f)));
    case 15: {
      OptF32 o{-0.0f};
      o.reset();
      return static_cast<uint64_t>(f32_bits(o.value_or(1.5f)));
    }

    // Group 2: struct_zero_transitions_and_const (16..23)
    case 16: {
      const OptPair o{Pair{0u, 0u}};
      return pack_pair(o.value_or(Pair{7u, 9u}));
    }
    case 17: {
      const OptPair o{};
      return pack_pair(o.value_or(Pair{7u, 9u}));
    }
    case 18: {
      OptPair o{Pair{0u, 0u}};
      o.reset();
      return pack_pair(o.value_or(Pair{5u, 6u}));
    }
    case 19: {
      OptPair o{};
      o.emplace(Pair{0u, 0u});
      return pack_pair(o.value_or(Pair{5u, 6u}));
    }
    case 20: {
      OptPair o{Pair{3u, 4u}};
      o = Pair{0u, 0u};
      return pack_pair(o.value_or(Pair{8u, 9u}));
    }
    case 21: {
      OptPair o{Pair{0u, 0u}};
      o = cuda::std::nullopt;
      return pack_pair(o.value_or(Pair{8u, 9u}));
    }
    case 22: {
      const OptU64 o{0ull};
      return o.value_or(static_cast<uint16_t>(99u));
    }
    case 23: {
      const OptU64 o{};
      return o.value_or(static_cast<uint16_t>(99u));
    }

    // Group 3: rvalue_move_only_and_zero_payload (24..31)
    case 24: {
      Counters c{};
      int32_t got = -1;
      {
        OptM o{cuda::std::in_place, &c, 0};
        MoveOnly res = cuda::std::move(o).value_or(MoveOnly(&c, 77));
        got = res.v;
      }
      return static_cast<uint64_t>(got) * 1000ull + c.moves * 10ull + (c.destroys > 0 ? 1ull : 0ull);
    }
    case 25: {
      Counters c{};
      int32_t got = -1;
      {
        OptM o{};
        MoveOnly res = cuda::std::move(o).value_or(MoveOnly(&c, 77));
        got = res.v;
      }
      return static_cast<uint64_t>(got) * 1000ull + c.moves * 10ull + (c.destroys > 0 ? 1ull : 0ull);
    }
    case 26: {
      Counters c{};
      int32_t got = -1;
      {
        OptM o{cuda::std::in_place, &c, 0};
        o.reset();
        MoveOnly res = cuda::std::move(o).value_or(MoveOnly(&c, 55));
        got = res.v;
      }
      return static_cast<uint64_t>(got);
    }
    case 27: {
      Counters c{};
      int32_t got = -1;
      {
        OptM o{};
        o.emplace(&c, 0);
        MoveOnly res = cuda::std::move(o).value_or(MoveOnly(&c, 55));
        got = res.v;
      }
      return static_cast<uint64_t>(got);
    }
    case 28: {
      Counters c{};
      MoveOnly res = OptM{cuda::std::in_place, &c, 0}.value_or(MoveOnly(&c, 33));
      return static_cast<uint64_t>(res.v);
    }
    case 29: {
      Counters c{};
      MoveOnly res = OptM{cuda::std::nullopt}.value_or(MoveOnly(&c, 33));
      return static_cast<uint64_t>(res.v);
    }
    case 30: {
      const OptI32 lval{0};
      return static_cast<uint64_t>(lval.value_or(123)) * 1000ull + static_cast<uint64_t>(OptI32{0}.value_or(456));
    }
    case 31: {
      const OptI32 lval{};
      return static_cast<uint64_t>(lval.value_or(123)) * 1000ull + static_cast<uint64_t>(OptI32{}.value_or(456));
    }
  }
  return 0;
}

}  // namespace optional_value_or_checks
