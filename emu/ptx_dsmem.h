// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_PTX_DSMEM_H
#define CUDA_EMU_PTX_DSMEM_H

// The engine of the plain ld, st, atom and red of .shared::cluster (PTX ISA 9.5 Sections 9.7.9.8, 9.7.13.3 and
// 9.7.13.5): distributed shared memory reached through a shared::cluster address, as mapa.shared::cluster gives it
// (the GB10 window of a rank) or as __cvta_generic_to_shared gives it for the block's own shared memory. The address
// can sit in a 32- or a 64-bit register, of which the low 32 bits count; an address outside the cluster's shared
// memory or a misaligned one stops the process with the instruction's name.
//
// The blocks of a cluster run side by side on host threads, so every access is a host atomic: plain ld and st as
// relaxed loads and stores, atom and red as read-modify-writes, all of them relaxed as a plain PTX atom is.
//
// The ordered forms (PTX ISA 9.5 Sections 9.7.9.8 and 9.7.9.10, 9.7.13.3 and 9.7.13.5) are the same accesses with
// their order: ld.relaxed and ld.acquire, st.relaxed and st.release, and the FP16, BF16 and FP32 add of atom and red,
// at .cta, .cluster, .gpu or .sys scope. A scope changes no value: the race check hears of it. A vector is one access
// for each element, as PTX has it, and .b128 is one access of 16 bytes. A load that finds the same bytes again and
// again, as one that waits for a flag, lets another lane run (emu::polled).
//
// Two of them stop, as a GB10 does not give what PTX defines (tests/dsmem_ptx_ordered_fp/README.md, gpuq gate 3069):
// - .v8: ptxas 13.5 builds ld and st .v8 of .shared::cluster as an access of element 0 alone;
// - add.noftz.f16x2 and .bf16x2 on the shared memory of another block of the cluster: the GB10 adds the two words as
//   integers of 32 bits, as it does for atomicAdd (emu/atomics.h). On the block's own shared memory it adds each half
//   as __hadd does, and so does this engine.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <type_traits>

#include "bulk.h"
#include "cuda_emu.h"
#include "rounding.h"

namespace emu::ptx::dsmem {

enum class Op : int { Add, Min, Max, Inc, Dec, And, Or, Xor, Exch };

// The bytes at a shared::cluster address. Of a 64-bit register a GB10 takes the low 32 bits and no more (gpuq 3086:
// bit 32 or bit 40 set reads what the 32-bit address reads), and so does this. Outside the cluster's shared memory it
// stops with `what`, where a GB10 ends the launch with cudaErrorIllegalAddress (700); misaligned, with the name of
// the instruction and the GB10's cudaErrorMisalignedAddress (716).
template <class T>
inline T* at(uint64_t address, size_t bytes, const char* what) {
  uint8_t* const p = ::emu::bulk::window(uint32_t(address), bytes, false, what);
  if ((reinterpret_cast<uintptr_t>(p) & (bytes - 1u)) != 0u) {
    const char* const end = strstr(what, ": ");
    char text[160];
    snprintf(text, sizeof text, "%.*s: a misaligned address, where a GB10 gives cudaErrorMisalignedAddress (716)",
             end ? int(end - what) : int(strlen(what)), what);
    ::emu::stop(text);
  }
  return reinterpret_cast<T*>(p);
}

// ld.shared::cluster{.v2,.v4}.{b,u,s}{8,16,32,64} and .f32/.f64 as their raw bits: N elements of T.
template <class T, unsigned N = 1>
inline void load(uint64_t address, T* out) {
  static_assert(std::is_unsigned_v<T> && (N == 1 || N == 2 || N == 4) && sizeof(T) * N <= 16);
  T* const p = at<T>(address, sizeof(T) * N, "ld.shared::cluster: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  for (unsigned i = 0; i < N; ++i) out[i] = __atomic_load_n(p + i, __ATOMIC_RELAXED);
}

template <class T>
inline T load(uint64_t address) {
  T v;
  load<T, 1>(address, &v);
  return v;
}

template <class T, unsigned N = 1>
inline void store(uint64_t address, const T* in) {
  static_assert(std::is_unsigned_v<T> && (N == 1 || N == 2 || N == 4) && sizeof(T) * N <= 16);
  T* const p = at<T>(address, sizeof(T) * N, "st.shared::cluster: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  for (unsigned i = 0; i < N; ++i) __atomic_store_n(p + i, in[i], __ATOMIC_RELAXED);
}

template <class T>
inline void store(uint64_t address, T v) {
  store<T, 1>(address, &v);
}

// atom and red .shared::cluster.{add,min,max,inc,dec,and,or,xor,exch}: the old value.
template <class T, Op O, bool Signed>
inline T rmw(uint64_t address, T arg) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  T* const p = at<T>(address, sizeof(T), "atom/red.shared::cluster: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  if constexpr (O == Op::Add) return __atomic_fetch_add(p, arg, __ATOMIC_RELAXED);
  if constexpr (O == Op::And) return __atomic_fetch_and(p, arg, __ATOMIC_RELAXED);
  if constexpr (O == Op::Or) return __atomic_fetch_or(p, arg, __ATOMIC_RELAXED);
  if constexpr (O == Op::Xor) return __atomic_fetch_xor(p, arg, __ATOMIC_RELAXED);
  if constexpr (O == Op::Exch) return __atomic_exchange_n(p, arg, __ATOMIC_RELAXED);
  T old = __atomic_load_n(p, __ATOMIC_RELAXED);
  for (;;) {
    T next;
    using S = std::make_signed_t<T>;
    if constexpr (O == Op::Min) {
      next = Signed ? (S(arg) < S(old) ? arg : old) : (arg < old ? arg : old);
    } else if constexpr (O == Op::Max) {
      next = Signed ? (S(arg) > S(old) ? arg : old) : (arg > old ? arg : old);
    } else if constexpr (O == Op::Inc) {
      next = old >= arg ? T(0) : T(old + 1u);  // PTX: (old >= b) ? 0 : old + 1
    } else {
      next = (old == T(0) || old > arg) ? arg : T(old - 1u);  // PTX: (old == 0 || old > b) ? b : old - 1
    }
    if (__atomic_compare_exchange_n(p, &old, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return old;
  }
}

// atom.shared::cluster.cas.b32/.b64: the old value.
template <class T>
inline T cas(uint64_t address, T compare, T value) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  T* const p = at<T>(address, sizeof(T), "atom.shared::cluster.cas: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  T expected = compare;
  __atomic_compare_exchange_n(p, &expected, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return expected;
}

// The order of an ld, st, atom or red, and its scope.
enum class Sem : int { Relaxed, Acquire, Release, AcqRel };
enum class Scope : uint32_t { Cta = 0, Cluster = 1, Gpu = 2, Sys = 2 };  // as the race check has them: block, cluster, all

namespace detail {
constexpr int memory_order(Sem s) {
  return s == Sem::Relaxed ? __ATOMIC_RELAXED : s == Sem::Acquire ? __ATOMIC_ACQUIRE : s == Sem::Release ? __ATOMIC_RELEASE : __ATOMIC_ACQ_REL;
}
template <class T>
inline uint64_t fold(const T* v, unsigned n) {
  uint64_t sum = 0;
  for (unsigned i = 0; i < n; ++i) {
    uint64_t lo = 0, hi = 0;
    if constexpr (sizeof(T) == 16) lo = uint64_t(v[i]), hi = uint64_t(v[i] >> 64);
    else lo = uint64_t(v[i]);
    sum = (sum * 0x100000001B3u ^ lo) * 0x100000001B3u ^ hi;
  }
  return sum;
}
}  // namespace detail

// ld.{relaxed,acquire}.{cta,cluster,gpu,sys}.shared::cluster{,.v2,.v4} of 8, 16, 32 or 64 bits, and .b128 (T is
// unsigned __int128, N is 1): N elements of T, as raw bits. The sign of an .s8 or .s16 is the caller's. N is 8 for
// .v8, which stops.
template <class T, unsigned N, Sem S, Scope C>
inline void load(uint64_t address, T* out) {
  static_assert((std::is_unsigned_v<T> || std::is_same_v<T, unsigned __int128>) && (N == 1 || N == 2 || N == 4 || N == 8) &&
                sizeof(T) * N <= 16 && (sizeof(T) < 16 || N == 1));
  static_assert(S == Sem::Relaxed || S == Sem::Acquire, "ld has .relaxed or .acquire");
  if constexpr (N == 8) ::emu::stop("ld.shared::cluster.v8: ptxas 13.5 builds it for a GB10 as a load of element 0 alone");
  T* const p = at<T>(address, sizeof(T) * N, "ld.relaxed/acquire.shared::cluster: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  for (unsigned i = 0; i < N; ++i) {
    if constexpr (sizeof(T) == 16) {
      ::emu::atomic_old(p + i, out + i, sizeof(T));
      ::emu::atomic_put(p + i, nullptr, sizeof(T), uint32_t(C), detail::memory_order(S), false);
    } else {
      ::emu::atomic_scope(uint32_t(C));
      out[i] = __atomic_load_n(p + i, detail::memory_order(S));
    }
  }
  ::emu::polled(address, detail::fold(out, N));
}

// st.{relaxed,release}.{cta,cluster,gpu,sys}.shared::cluster{,.v2,.v4}, and .b128; .v8 stops.
template <class T, unsigned N, Sem S, Scope C>
inline void store(uint64_t address, const T* in) {
  static_assert((std::is_unsigned_v<T> || std::is_same_v<T, unsigned __int128>) && (N == 1 || N == 2 || N == 4 || N == 8) &&
                sizeof(T) * N <= 16 && (sizeof(T) < 16 || N == 1));
  static_assert(S == Sem::Relaxed || S == Sem::Release, "st has .relaxed or .release");
  if constexpr (N == 8) ::emu::stop("st.shared::cluster.v8: ptxas 13.5 builds it for a GB10 as a store of element 0 alone");
  T* const p = at<T>(address, sizeof(T) * N, "st.relaxed/release.shared::cluster: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)");
  for (unsigned i = 0; i < N; ++i) {
    if constexpr (sizeof(T) == 16) {
      ::emu::atomic_put(p + i, in + i, sizeof(T), uint32_t(C), detail::memory_order(S), true);
    } else {
      ::emu::atomic_scope(uint32_t(C));
      __atomic_store_n(p + i, in[i], detail::memory_order(S));
    }
  }
}

// The types of the add of atom and red on numbers: .noftz.f16, .noftz.f16x2, .noftz.bf16, .noftz.bf16x2 and .f32.
enum class Fp : int { F16, F16x2, BF16, BF16x2, F32 };

namespace detail {
struct Half {
  typedef uint16_t Value, Bits;
  static constexpr int M = 10, E = 5;
  static constexpr Bits kNan = 0x7FFFu;
};
struct Brain {
  typedef uint16_t Value, Bits;
  static constexpr int M = 7, E = 8;
  static constexpr Bits kNan = 0x7FFFu;
};
// Rounded to nearest once, subnormal numbers kept, and a NaN, of either operand, as the one NaN of its type
// (0x7FFF, 0x7FFFFFFF): as __hadd and __fadd_rn are on a GB10, and atom and red on shared memory.
template <class F>
inline uint16_t half_sum(uint16_t a, uint16_t b) { return ::emu::rounding::add<F, ::emu::rounding::rn>(a, b); }
inline uint32_t sum(Fp f, uint32_t a, uint32_t b) {
  switch (f) {
    case Fp::F16: return half_sum<Half>(uint16_t(a), uint16_t(b));
    case Fp::BF16: return half_sum<Brain>(uint16_t(a), uint16_t(b));
    case Fp::F16x2: return uint32_t(half_sum<Half>(uint16_t(a >> 16), uint16_t(b >> 16))) << 16 | half_sum<Half>(uint16_t(a), uint16_t(b));
    case Fp::BF16x2: return uint32_t(half_sum<Brain>(uint16_t(a >> 16), uint16_t(b >> 16))) << 16 | half_sum<Brain>(uint16_t(a), uint16_t(b));
    default: return ::emu::bits<uint32_t>(::emu::rounding::add<::emu::rounding::F32, ::emu::rounding::rn>(::emu::bits<float>(a), ::emu::bits<float>(b)));
  }
}
}  // namespace detail

// atom{.sem}{.scope}.shared::cluster.add and red{.sem}{.scope}.shared::cluster.add of Fp F: the old bits (16 of them
// for .f16 and .bf16). Each half of a pair is added by itself, in one access of 32 bits, in the block's own shared
// memory alone.
template <Fp F, Sem S, Scope C>
inline uint32_t add(uint64_t address, uint32_t arg) {
  constexpr int order = detail::memory_order(S), failure = (S == Sem::Acquire || S == Sem::AcqRel) ? __ATOMIC_ACQUIRE : __ATOMIC_RELAXED;
  const char* const what = "atom/red.shared::cluster.add on FP16, BF16 or FP32: an address outside the cluster's shared memory, where a GB10 gives cudaErrorIllegalAddress (700)";
  if constexpr (F == Fp::F16 || F == Fp::BF16) {
    uint16_t* const p = at<uint16_t>(address, 2, what);
    uint16_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
    ::emu::atomic_scope(uint32_t(C));
    while (!__atomic_compare_exchange_n(p, &old, uint16_t(detail::sum(F, old, arg)), false, order, failure)) ::emu::atomic_scope(uint32_t(C));
    return old;
  } else {
    uint32_t* const p = at<uint32_t>(address, 4, what);
    if ((F == Fp::F16x2 || F == Fp::BF16x2) && !::emu::cluster_shared(p, true))
      ::emu::stop("atom/red.shared::cluster.add.noftz.f16x2/bf16x2 on the shared memory of another block, where a GB10 adds the two words as integers");
    uint32_t old = __atomic_load_n(p, __ATOMIC_RELAXED);
    ::emu::atomic_scope(uint32_t(C));
    while (!__atomic_compare_exchange_n(p, &old, detail::sum(F, old, arg), false, order, failure)) ::emu::atomic_scope(uint32_t(C));
    return old;
  }
}

}  // namespace emu::ptx::dsmem

#endif  // CUDA_EMU_PTX_DSMEM_H
