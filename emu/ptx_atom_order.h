#ifndef CUDA_EMU_PTX_ATOM_ORDER_H
#define CUDA_EMU_PTX_ATOM_ORDER_H

// PTX ISA 9.5 Section 9.7.12 memory-ordered & scoped integer scalar atom & red
// helpers for all 1,170 sm_121a-accepted forms across {global, shared, shared::cta}.

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

namespace emu::ptx::atom_order {

enum class Op : int {
  Add,
  Min,
  Max,
  Inc,
  Dec,
  And,
  Or,
  Xor,
  Exch,
  Cas,
};

enum class Order : int {
  Relaxed = __ATOMIC_RELAXED,
  Acquire = __ATOMIC_ACQUIRE,
  Release = __ATOMIC_RELEASE,
  AcqRel = __ATOMIC_ACQ_REL,
};

template <bool Shared, size_t Align>
inline void* resolve(uint64_t addr) {
  void* p = nullptr;
  if constexpr (Shared) {
    p = ::emu::from_shared(addr);
    if (!p) ::emu::stop("ptx ordered atom/red: null shared address");
  } else {
    if (addr == 0u) ::emu::stop("ptx ordered atom/red: null global address");
    p = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
  }
  if ((reinterpret_cast<uintptr_t>(p) & (Align - 1u)) != 0u) {
    ::emu::stop("ptx ordered atom/red: misaligned address");
  }
  return p;
}

template <class T, Op O, bool Signed, bool Shared, Order Ord>
inline T rmw_once(uint64_t addr, T arg) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  constexpr int kOrd = static_cast<int>(Ord);
  constexpr int kFailOrd =
      (Ord == Order::Acquire || Ord == Order::AcqRel) ? __ATOMIC_ACQUIRE : __ATOMIC_RELAXED;
  auto* ptr = static_cast<T*>(resolve<Shared, sizeof(T)>(addr));
  if constexpr (O == Op::Add) {
    return __atomic_fetch_add(ptr, arg, kOrd);
  } else if constexpr (O == Op::And) {
    return __atomic_fetch_and(ptr, arg, kOrd);
  } else if constexpr (O == Op::Or) {
    return __atomic_fetch_or(ptr, arg, kOrd);
  } else if constexpr (O == Op::Xor) {
    return __atomic_fetch_xor(ptr, arg, kOrd);
  } else if constexpr (O == Op::Exch) {
    return __atomic_exchange_n(ptr, arg, kOrd);
  } else {
    T old = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    for (;;) {
      T next = old;
      if constexpr (O == Op::Min) {
        if constexpr (Signed) {
          using S = std::make_signed_t<T>;
          next = (static_cast<S>(arg) < static_cast<S>(old)) ? arg : old;
        } else {
          next = (arg < old) ? arg : old;
        }
      } else if constexpr (O == Op::Max) {
        if constexpr (Signed) {
          using S = std::make_signed_t<T>;
          next = (static_cast<S>(arg) > static_cast<S>(old)) ? arg : old;
        } else {
          next = (arg > old) ? arg : old;
        }
      } else if constexpr (O == Op::Inc) {
        next = (old >= arg) ? T(0) : T(old + 1u);
      } else if constexpr (O == Op::Dec) {
        next = (old == T(0) || old > arg) ? arg : T(old - 1u);
      }
      if (__atomic_compare_exchange_n(ptr, &old, next, true, kOrd, kFailOrd)) {
        return old;
      }
    }
  }
}

// What the operation leaves in memory, from the value it found.
template <class T, Op O, bool Signed>
inline T rmw_result(T old, T arg) {
  using S = std::make_signed_t<T>;
  if constexpr (O == Op::Add) return T(old + arg);
  else if constexpr (O == Op::And) return T(old & arg);
  else if constexpr (O == Op::Or) return T(old | arg);
  else if constexpr (O == Op::Xor) return T(old ^ arg);
  else if constexpr (O == Op::Exch) return arg;
  else if constexpr (O == Op::Min) return Signed ? (S(arg) < S(old) ? arg : old) : (arg < old ? arg : old);
  else if constexpr (O == Op::Max) return Signed ? (S(arg) > S(old) ? arg : old) : (arg > old ? arg : old);
  else if constexpr (O == Op::Inc) return old >= arg ? T(0) : T(old + 1u);
  else return (old == T(0) || old > arg) ? arg : T(old - 1u);
}

// An atom that changes nothing is a load: a lane that waits with it, finding the same word
// again and again, lets another one run (emu::polled), as the plain atomics of nv_atomics.h do.
template <class T, Op O, bool Signed, bool Shared, Order Ord>
inline T rmw(uint64_t addr, T arg) {
  const T old = rmw_once<T, O, Signed, Shared, Ord>(addr, arg);
  if (rmw_result<T, O, Signed>(old, arg) == old) ::emu::polled(addr, uint64_t(old));
  return old;
}

template <class T, bool Shared, Order Ord>
inline T cas(uint64_t addr, T cmp, T val) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  constexpr int kOrd = static_cast<int>(Ord);
  constexpr int kFailOrd =
      (Ord == Order::Acquire || Ord == Order::AcqRel) ? __ATOMIC_ACQUIRE : __ATOMIC_RELAXED;
  auto* ptr = static_cast<T*>(resolve<Shared, sizeof(T)>(addr));
  T expected = cmp;
  // One that fails, or stores what was there, is a load (see rmw).
  if (!__atomic_compare_exchange_n(ptr, &expected, val, false, kOrd, kFailOrd) || val == cmp)
    ::emu::polled(addr, uint64_t(expected));
  return expected;
}

}  // namespace emu::ptx::atom_order

#endif  // CUDA_EMU_PTX_ATOM_ORDER_H
