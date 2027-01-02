// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_PTX_DSMEM_H
#define CUDA_EMU_PTX_DSMEM_H

// The engine of the plain ld, st, atom and red of .shared::cluster (PTX ISA 9.5 Sections 9.7.9.8, 9.7.13.3 and
// 9.7.13.5): distributed shared memory reached through a shared::cluster address, as mapa.shared::cluster gives it
// (the GB10 window of a rank) or as __cvta_generic_to_shared gives it for the block's own shared memory. The address
// can sit in a 32- or a 64-bit register; a value past 32 bits, an address outside the cluster's shared memory or a
// misaligned one stops the process with the instruction's name.
//
// The blocks of a cluster run side by side on host threads, so every access is a host atomic: plain ld and st as
// relaxed loads and stores, atom and red as read-modify-writes, all of them relaxed as a plain PTX atom is.

#include <stddef.h>
#include <stdint.h>

#include <type_traits>

#include "bulk.h"
#include "cuda_emu.h"

namespace emu::ptx::dsmem {

enum class Op : int { Add, Min, Max, Inc, Dec, And, Or, Xor, Exch };

template <class T>
inline T* at(uint64_t address, size_t bytes, const char* what) {
  if (address > UINT32_MAX) ::emu::stop(what);
  uint8_t* const p = ::emu::bulk::window(uint32_t(address), bytes, false, what);
  if ((reinterpret_cast<uintptr_t>(p) & (bytes - 1u)) != 0u) ::emu::stop(what);
  return reinterpret_cast<T*>(p);
}

// ld.shared::cluster{.v2,.v4}.{b,u,s}{8,16,32,64} and .f32/.f64 as their raw bits: N elements of T.
template <class T, unsigned N = 1>
inline void load(uint64_t address, T* out) {
  static_assert(std::is_unsigned_v<T> && (N == 1 || N == 2 || N == 4) && sizeof(T) * N <= 16);
  T* const p = at<T>(address, sizeof(T) * N, "ld.shared::cluster: an address outside the cluster's shared memory");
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
  T* const p = at<T>(address, sizeof(T) * N, "st.shared::cluster: an address outside the cluster's shared memory");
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
  T* const p = at<T>(address, sizeof(T), "atom/red.shared::cluster: an address outside the cluster's shared memory");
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
  T* const p = at<T>(address, sizeof(T), "atom.shared::cluster.cas: an address outside the cluster's shared memory");
  T expected = compare;
  __atomic_compare_exchange_n(p, &expected, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return expected;
}

}  // namespace emu::ptx::dsmem

#endif  // CUDA_EMU_PTX_DSMEM_H
