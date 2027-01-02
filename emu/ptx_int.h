// SPDX-License-Identifier: Apache-2.0
// Integer arithmetic operations (PTX ISA 9.5 Section 9.7.1) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_INT_H
#define CUDA_EMULATOR_PTX_INT_H

#include "cuda_emu.h"

namespace emu::ptx::intops {

inline uint32_t clamp_s32(int64_t v) {
  if (v < INT32_MIN) return uint32_t(INT32_MIN);
  if (v > INT32_MAX) return uint32_t(INT32_MAX);
  return uint32_t(int32_t(v));
}

template <class T>
inline T add(T a, T b) { return T(a + b); }

inline uint32_t add_sat_s32(uint32_t a, uint32_t b) {
  return clamp_s32(int64_t(int32_t(a)) + int64_t(int32_t(b)));
}

template <class T>
inline T sub(T a, T b) { return T(a - b); }

inline uint32_t sub_sat_s32(uint32_t a, uint32_t b) {
  return clamp_s32(int64_t(int32_t(a)) - int64_t(int32_t(b)));
}

template <class T>
inline T mul_lo(T a, T b) { return T(a * b); }

template <bool Signed>
inline uint16_t mul_hi(uint16_t a, uint16_t b) {
  if constexpr (Signed) {
    return uint16_t(uint32_t(int32_t(int16_t(a)) * int32_t(int16_t(b))) >> 16);
  }
  return uint16_t((uint32_t(a) * uint32_t(b)) >> 16);
}

template <bool Signed>
inline uint32_t mul_hi(uint32_t a, uint32_t b) {
  if constexpr (Signed) {
    return uint32_t(uint64_t(int64_t(int32_t(a)) * int64_t(int32_t(b))) >> 32);
  }
  return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
}

template <bool Signed>
inline uint64_t mul_hi(uint64_t a, uint64_t b) {
  if constexpr (Signed) {
    const __int128 p = __int128(int64_t(a)) * __int128(int64_t(b));
    return uint64_t((unsigned __int128)(p) >> 64);
  }
  return uint64_t(((unsigned __int128)(a) * (unsigned __int128)(b)) >> 64);
}

template <bool Signed>
inline uint32_t mul_wide(uint16_t a, uint16_t b) {
  if constexpr (Signed) {
    return uint32_t(int32_t(int16_t(a)) * int32_t(int16_t(b)));
  }
  return uint32_t(a) * uint32_t(b);
}

template <bool Signed>
inline uint64_t mul_wide(uint32_t a, uint32_t b) {
  if constexpr (Signed) {
    return uint64_t(int64_t(int32_t(a)) * int64_t(int32_t(b)));
  }
  return uint64_t(a) * uint64_t(b);
}

template <class T>
inline T mad_lo(T a, T b, T c) { return T(T(a * b) + c); }

template <bool Signed, class T>
inline T mad_hi(T a, T b, T c) { return T(mul_hi<Signed>(a, b) + c); }

inline uint32_t mad_hi_sat_s32(uint32_t a, uint32_t b, uint32_t c) {
  const int64_t hi = int64_t(int32_t(mul_hi<true>(a, b)));
  return clamp_s32(hi + int64_t(int32_t(c)));
}

template <bool Signed, class T, class W>
inline W mad_wide(T a, T b, W c) { return W(mul_wide<Signed>(a, b) + c); }

template <bool Signed, bool Hi>
inline uint32_t mul24(uint32_t a, uint32_t b) {
  if constexpr (Signed) {
    const int32_t sa = int32_t(a << 8) >> 8;
    const int32_t sb = int32_t(b << 8) >> 8;
    const uint64_t p = uint64_t(int64_t(sa) * int64_t(sb));
    return Hi ? uint32_t(p >> 16) : uint32_t(p);
  }
  const uint64_t p = uint64_t(a & 0xFFFFFFu) * uint64_t(b & 0xFFFFFFu);
  return Hi ? uint32_t(p >> 16) : uint32_t(p);
}

template <bool Signed, bool Hi>
inline uint32_t mad24(uint32_t a, uint32_t b, uint32_t c) {
  return uint32_t(mul24<Signed, Hi>(a, b) + c);
}

inline uint32_t mad24_hi_sat_s32(uint32_t a, uint32_t b, uint32_t c) {
  const int64_t hi = int64_t(int32_t(mul24<true, true>(a, b)));
  return clamp_s32(hi + int64_t(int32_t(c)));
}

template <bool Signed, class T>
inline T div_int(T a, T b) {
  if (b == 0) stop("div: integer division by zero");
  if constexpr (Signed) {
    using S = std::make_signed_t<T>;
    const S sa = S(a), sb = S(b);
    constexpr S smin = S(T(1) << (8 * sizeof(T) - 1));
    if (sa == smin && sb == S(-1)) return a;
    return T(S(sa / sb));
  }
  return T(a / b);
}

template <bool Signed, class T>
inline T rem_int(T a, T b) {
  if (b == 0) stop("rem: integer division by zero");
  if constexpr (Signed) {
    using S = std::make_signed_t<T>;
    const S sa = S(a), sb = S(b);
    constexpr S smin = S(T(1) << (8 * sizeof(T) - 1));
    if (sa == smin && sb == S(-1)) return T(0);
    return T(S(sa % sb));
  }
  return T(a % b);
}

template <class T>
inline T neg_s(T a) { return T(T(0) - a); }

template <class T>
inline T abs_s(T a) {
  constexpr unsigned msb = 8 * sizeof(T) - 1;
  return (a >> msb) ? T(T(0) - a) : a;
}

template <bool Signed, class T>
inline T min_int(T a, T b) {
  if constexpr (Signed) {
    using S = std::make_signed_t<T>;
    return S(a) < S(b) ? a : b;
  }
  return a < b ? a : b;
}

template <bool Signed, class T>
inline T max_int(T a, T b) {
  if constexpr (Signed) {
    using S = std::make_signed_t<T>;
    return S(a) > S(b) ? a : b;
  }
  return a > b ? a : b;
}

inline uint32_t min_relu_s32(uint32_t a, uint32_t b) {
  const int32_t r = int32_t(a) < int32_t(b) ? int32_t(a) : int32_t(b);
  return r < 0 ? 0u : uint32_t(r);
}

inline uint32_t max_relu_s32(uint32_t a, uint32_t b) {
  const int32_t r = int32_t(a) > int32_t(b) ? int32_t(a) : int32_t(b);
  return r < 0 ? 0u : uint32_t(r);
}

template <bool Signed>
inline uint32_t sad(uint32_t a, uint32_t b, uint32_t c) {
  if constexpr (Signed) {
    const int64_t diff = int64_t(int32_t(a)) - int64_t(int32_t(b));
    const uint32_t ad = uint32_t(diff < 0 ? -diff : diff);
    return uint32_t(ad + c);
  }
  const uint32_t ad = a >= b ? (a - b) : (b - a);
  return uint32_t(ad + c);
}

// sad on 16- and 64-bit registers: c + |a - b| in the register width.
template <class R, bool Signed>
inline R sad_wide(R a, R b, R c) {
  using S = std::make_signed_t<R>;
  const bool lower = Signed ? S(a) < S(b) : a < b;
  return R(R(lower ? b - a : a - b) + c);
}

// cvt.pack.sat: a and b clamped to Bits-bit integers, a above b; with c, the low bits of c above both.
template <unsigned Bits, bool Signed>
inline uint32_t pack_sat_lane(uint32_t v) {
  const int64_t lo = Signed ? -(int64_t(1) << (Bits - 1)) : 0;
  const int64_t hi = Signed ? (int64_t(1) << (Bits - 1)) - 1 : (int64_t(1) << Bits) - 1;
  const int64_t x = int32_t(v);
  return uint32_t(x < lo ? lo : x > hi ? hi : x) & uint32_t((uint64_t(1) << Bits) - 1);
}

template <unsigned Bits, bool Signed>
inline uint32_t pack_sat(uint32_t a, uint32_t b) {
  return uint32_t(pack_sat_lane<Bits, Signed>(a) << Bits | pack_sat_lane<Bits, Signed>(b));
}

template <unsigned Bits, bool Signed>
inline uint32_t pack_sat_c(uint32_t a, uint32_t b, uint32_t c) {
  return uint32_t(uint64_t(c) << (2 * Bits)) | pack_sat<Bits, Signed>(a, b);
}

}  // namespace emu::ptx::intops

#endif
