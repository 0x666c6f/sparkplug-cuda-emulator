// SPDX-License-Identifier: Apache-2.0
// Memory-ordered loads and stores (PTX ISA 9.5 Section 9.7.8: ld.{relaxed,acquire}, st.{relaxed,release}) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_MEM_ORDER_H
#define CUDA_EMULATOR_PTX_MEM_ORDER_H

#include "cuda_emu.h"

namespace emu::ptx::memorder {

enum class Order { Relaxed = __ATOMIC_RELAXED, Acquire = __ATOMIC_ACQUIRE, Release = __ATOMIC_RELEASE };

template <class Raw, bool Shared>
inline Raw* resolve(uint64_t addr) {
  running_lane();
  void* ptr = nullptr;
  if constexpr (Shared) {
    ptr = from_shared(addr);
    if (!ptr) stop("mem_order: invalid shared address");
  } else {
    if (!addr) stop("mem_order: null global pointer");
    ptr = reinterpret_cast<void*>(uintptr_t(addr));
    if (in_block(ptr)) stop("mem_order: global access inside shared memory");
  }
  if (uintptr_t(ptr) % alignof(Raw) != 0) stop("mem_order: misaligned address");
  return static_cast<Raw*>(ptr);
}

/* What emu::polled needs of one load: the host address of the word and its bits. */
template <class Raw>
inline void polled_value(const Raw* ptr, const Raw& v) {
  uint64_t sum = 0;
  unsigned char b[sizeof(Raw)];
  __builtin_memcpy(b, &v, sizeof b);
  for (unsigned char x : b) sum = sum * 257 + x;
  ::emu::polled(uint64_t(uintptr_t(ptr)), sum);
}

template <class Out, class Raw, bool Shared, Order Ord>
inline Out load(uint64_t addr) {
  static_assert(sizeof(Out) == sizeof(Raw), "load carrier width mismatch");
  Raw* ptr = resolve<Raw, Shared>(addr);
  Raw bits_val = 0;
  __atomic_load(ptr, &bits_val, static_cast<int>(Ord));
  polled_value(ptr, bits_val);   // a load in a loop that waits gives the other warps their turn
  return ::emu::bits<Out>(bits_val);
}

template <class In, class Raw, bool Shared, Order Ord>
inline void store(uint64_t addr, In value) {
  static_assert(sizeof(In) == sizeof(Raw), "store carrier width mismatch");
  Raw* ptr = resolve<Raw, Shared>(addr);
  Raw bits_val = ::emu::bits<Raw>(value);
  __atomic_store(ptr, &bits_val, static_cast<int>(Ord));
}

/* Vectors (ld/st .v2, .v4, .v8 with an order): N elements, each an access of the order, at an address that is a multiple of the whole
 * vector and, in shared memory, inside this block's. */
template <class T, unsigned N>
struct Vec {
  T v[N];
};

template <class Raw, unsigned N, bool Shared>
inline Raw* resolve_vec(uint64_t addr) {
  running_lane();
  constexpr size_t bytes = sizeof(Raw) * N;
  void* ptr = nullptr;
  if constexpr (Shared) {
    ptr = from_shared(addr);
    if (!ptr) stop("mem_order: invalid shared address");
    check_shared(ptr, bytes, bytes, "mem_order: a vector outside shared memory or not aligned");
  } else {
    if (!addr) stop("mem_order: null global pointer");
    ptr = reinterpret_cast<void*>(uintptr_t(addr));
    if (in_block(ptr)) stop("mem_order: global access inside shared memory");
    if (uintptr_t(ptr) % bytes != 0) stop("mem_order: misaligned vector");
  }
  return static_cast<Raw*>(ptr);
}

template <class Out, class Raw, unsigned N, bool Shared, Order Ord>
inline Vec<Out, N> load_vec(uint64_t addr) {
  static_assert(sizeof(Out) == sizeof(Raw), "load carrier width mismatch");
  Raw* ptr = resolve_vec<Raw, N, Shared>(addr);
  Vec<Out, N> out{};
  for (unsigned i = 0; i < N; ++i) {
    Raw bits_val = 0;
    __atomic_load(ptr + i, &bits_val, static_cast<int>(Ord));
    out.v[i] = ::emu::bits<Out>(bits_val);
  }
  return out;
}

template <class Raw, unsigned N, bool Shared, Order Ord, class In>
inline void store_vec(uint64_t addr, const In (&values)[N]) {
  static_assert(sizeof(In) == sizeof(Raw), "store carrier width mismatch");
  Raw* ptr = resolve_vec<Raw, N, Shared>(addr);
  for (unsigned i = 0; i < N; ++i) {
    Raw bits_val = ::emu::bits<Raw>(values[i]);
    __atomic_store(ptr + i, &bits_val, static_cast<int>(Ord));
  }
}

}  // namespace emu::ptx::memorder

#endif
