#ifndef CUDA_EMU_PTX_ATOM_SCALAR_H
#define CUDA_EMU_PTX_ATOM_SCALAR_H

// PTX ISA 9.5 Section 9.7.12 plain integer scalar atom & red helpers
// for all 126 sm_121a-accepted forms across {global, shared, shared::cta}.

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

namespace emu::ptx::atom_scalar {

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

template <bool Shared, size_t Align>
inline void* resolve(uint64_t addr) {
  void* p = nullptr;
  if constexpr (Shared) {
    p = ::emu::from_shared(addr);
    if (!p) ::emu::stop("ptx atom/red: null shared address");
  } else {
    if (addr == 0u) ::emu::stop("ptx atom/red: null global address");
    p = reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
  }
  if ((reinterpret_cast<uintptr_t>(p) & (Align - 1u)) != 0u) {
    ::emu::stop("ptx atom/red: misaligned address");
  }
  return p;
}

template <class T, Op O, bool Signed, bool Shared>
inline T rmw(uint64_t addr, T arg) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  auto* ptr = static_cast<T*>(resolve<Shared, sizeof(T)>(addr));
  // An atom that leaves the word as it was is a load: in a loop that waits it gives the other warps their turn, as emu::nv_atomics does.
  const auto kept = [ptr](T old) { ::emu::polled(uint64_t(uintptr_t(ptr)), uint64_t(old)); return old; };
  if constexpr (O == Op::Add) {
    const T old = __atomic_fetch_add(ptr, arg, __ATOMIC_RELAXED);
    return arg == 0 ? kept(old) : old;
  } else if constexpr (O == Op::And) {
    const T old = __atomic_fetch_and(ptr, arg, __ATOMIC_RELAXED);
    return (old & arg) == old ? kept(old) : old;
  } else if constexpr (O == Op::Or) {
    const T old = __atomic_fetch_or(ptr, arg, __ATOMIC_RELAXED);
    return (old | arg) == old ? kept(old) : old;
  } else if constexpr (O == Op::Xor) {
    const T old = __atomic_fetch_xor(ptr, arg, __ATOMIC_RELAXED);
    return arg == 0 ? kept(old) : old;
  } else if constexpr (O == Op::Exch) {
    const T old = __atomic_exchange_n(ptr, arg, __ATOMIC_RELAXED);
    return old == arg ? kept(old) : old;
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
        // PTX ISA: (old >= arg) ? 0 : old + 1
        next = (old >= arg) ? T(0) : T(old + 1u);
      } else if constexpr (O == Op::Dec) {
        // PTX ISA: (old == 0 || old > arg) ? arg : old - 1
        next = (old == T(0) || old > arg) ? arg : T(old - 1u);
      }
      if (__atomic_compare_exchange_n(ptr, &old, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        return next == old ? kept(old) : old;
      }
    }
  }
}

template <class T, bool Shared>
inline T cas(uint64_t addr, T cmp, T val) {
  static_assert(std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>);
  auto* ptr = static_cast<T*>(resolve<Shared, sizeof(T)>(addr));
  T expected = cmp;
  // one that fails, or that writes the value that was there, is a load (see rmw)
  if (!__atomic_compare_exchange_n(ptr, &expected, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED) || val == cmp)
    ::emu::polled(uint64_t(uintptr_t(ptr)), uint64_t(expected));
  return expected;
}

}  // namespace emu::ptx::atom_scalar

#endif  // CUDA_EMU_PTX_ATOM_SCALAR_H
