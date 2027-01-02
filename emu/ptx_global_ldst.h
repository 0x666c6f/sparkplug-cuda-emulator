#ifndef CUDA_EMU_PTX_GLOBAL_LDST_H
#define CUDA_EMU_PTX_GLOBAL_LDST_H

// PTX ISA 9.5 Section 9.7.8 plain and .volatile global-memory scalar, vector
// (.v2/.v4), 128-bit (.b128), and Blackwell sm_121a 256-bit (.v4.{b64,u64,s64,f64})
// load/store helpers (171 new forms alongside existing ld.global.u32 = 172 total).

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace emu::ptx::global_ldst {

template <class T, unsigned N>
struct Vec {
  T v[N];
};

template <unsigned Width>
using Elem = std::conditional_t<
    Width == 1, uint8_t,
    std::conditional_t<Width == 2, uint16_t,
                       std::conditional_t<Width == 4, uint32_t, uint64_t>>>;

inline void* resolve_global(uint64_t addr, size_t total_bytes) {
  if (addr == 0u) ::emu::stop("ptx global ld/st: null global address");
  // PTX natural alignment: 1, 2, 4, 8, 16, or 32 bytes (Blackwell 256-bit .v4.*64)
  if ((static_cast<uintptr_t>(addr) & (total_bytes - 1u)) != 0u) {
    ::emu::stop("ptx global ld/st: misaligned global address");
  }
  return reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
}

template <bool Volatile>
inline void raw_read(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
    if (total_bytes == 1) {
      uint8_t v = 0;
      __atomic_load(static_cast<const uint8_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 1);
    } else if (total_bytes == 2) {
      uint16_t v = 0;
      __atomic_load(static_cast<const uint16_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 2);
    } else if (total_bytes == 4) {
      uint32_t v = 0;
      __atomic_load(static_cast<const uint32_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 4);
    } else if (total_bytes == 8) {
      uint64_t v = 0;
      __atomic_load(static_cast<const uint64_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 8);
    } else {
      const size_t nwords = total_bytes / 8u;
      const auto* s = static_cast<const uint64_t*>(src);
      uint64_t words[4] = {0, 0, 0, 0};
      for (size_t i = 0; i < nwords; ++i) {
        __atomic_load(&s[i], &words[i], __ATOMIC_ACQUIRE);
      }
      memcpy(dst, words, total_bytes);
    }
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <bool Volatile>
inline void raw_write(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    if (total_bytes == 1) {
      uint8_t v = 0;
      memcpy(&v, src, 1);
      __atomic_store(static_cast<uint8_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 2) {
      uint16_t v = 0;
      memcpy(&v, src, 2);
      __atomic_store(static_cast<uint16_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 4) {
      uint32_t v = 0;
      memcpy(&v, src, 4);
      __atomic_store(static_cast<uint32_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 8) {
      uint64_t v = 0;
      memcpy(&v, src, 8);
      __atomic_store(static_cast<uint64_t*>(dst), &v, __ATOMIC_RELEASE);
    } else {
      const size_t nwords = total_bytes / 8u;
      uint64_t words[4] = {0, 0, 0, 0};
      memcpy(words, src, total_bytes);
      auto* d = static_cast<uint64_t*>(dst);
      for (size_t i = 0; i < nwords; ++i) {
        __atomic_store(&d[i], &words[i], __ATOMIC_RELEASE);
      }
    }
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <class Reg, unsigned Width, unsigned N, bool Signed, bool Volatile>
inline Vec<Reg, N> load(uint64_t addr) {
  constexpr size_t total_bytes = size_t(Width) * N;
  const void* src = resolve_global(addr, total_bytes);
  Vec<Reg, N> out{};
  if constexpr (Width == sizeof(Reg)) {
    raw_read<Volatile>(out.v, src, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    raw_read<Volatile>(raw, src, total_bytes);
    constexpr uint64_t sign_bit = uint64_t(1) << (8u * Width - 1u);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = raw[i];
      out.v[i] = static_cast<Reg>(Signed ? ((v ^ sign_bit) - sign_bit) : v);
    }
  }
  // As the generic loads: a lane that finds the same words again and again, such as one
  // that polls a flag with ld.volatile.global, lets another one run (emu::polled).
  uint64_t sum = 0;
  for (unsigned i = 0; i < N; ++i) {
    uint64_t word = 0;
    memcpy(&word, &out.v[i], sizeof(Reg) < 8 ? sizeof(Reg) : 8);
    sum = sum * 31 + word;
  }
  ::emu::polled(addr, sum);
  return out;
}

template <unsigned Width, bool Volatile, class Reg, unsigned N>
inline void store(uint64_t addr, const Reg (&vals)[N]) {
  constexpr size_t total_bytes = size_t(Width) * N;
  void* dst = resolve_global(addr, total_bytes);
  if constexpr (Width == sizeof(Reg)) {
    raw_write<Volatile>(dst, vals, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    for (unsigned i = 0; i < N; ++i) raw[i] = static_cast<Elem<Width>>(vals[i]);
    raw_write<Volatile>(dst, raw, total_bytes);
  }
}

}  // namespace emu::ptx::global_ldst

#endif  // CUDA_EMU_PTX_GLOBAL_LDST_H
