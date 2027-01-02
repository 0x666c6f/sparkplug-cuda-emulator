// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_CUDA_FP8_H
#define CUDA_EMU_CUDA_FP8_H

#include "../small_float.h"
#include "cuda_bf16.h"

#include <type_traits>

// CUDA announces the FP8 types to C++ code that tests for them.
#if defined(__cplusplus)
#define __CUDA_FP8_TYPES_EXIST__
#endif

using __nv_fp8_storage_t = uint8_t;
using __nv_fp8x2_storage_t = uint16_t;
using __nv_fp8x4_storage_t = uint32_t;
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };

namespace emu::small_float {

template <unsigned M>
inline uint16_t fp8_expand(uint8_t x, __nv_fp8_interpretation_t kind) {
  const unsigned mag = x & 127;
  if (kind == __NV_E5M2) {
    if (mag > 124) return 0x7fff;
    if (M == 10) return unsigned(x) << 8;  // same exponent and bias, including subnormals
    if (mag == 124) return (x & 128 ? 0x8000 : 0) | 0x7f80;
    return expand<7>(x, {5, 2});
  }
  return mag == 127 ? 0x7fff : expand<M>(x, {4, 3});
}

}  // namespace emu::small_float

static inline __half_raw __nv_cvt_fp8_to_halfraw(uint8_t x, __nv_fp8_interpretation_t kind) {
  return {emu::small_float::fp8_expand<10>(x, kind)};
}
static inline __half2_raw __nv_cvt_fp8x2_to_halfraw2(uint16_t x, __nv_fp8_interpretation_t kind) {
  return {__nv_cvt_fp8_to_halfraw(x, kind).x, __nv_cvt_fp8_to_halfraw(x >> 8, kind).x};
}
static inline __nv_bfloat16_raw __nv_cvt_fp8_to_bf16raw(uint8_t x, __nv_fp8_interpretation_t kind) {
  return {emu::small_float::fp8_expand<7>(x, kind)};
}
static inline __nv_bfloat162_raw __nv_cvt_fp8x2_to_bf162raw(uint16_t x, __nv_fp8_interpretation_t kind) {
  return {__nv_cvt_fp8_to_bf16raw(x, kind).x, __nv_cvt_fp8_to_bf16raw(x >> 8, kind).x};
}

static inline __nv_bfloat16_raw __nv_cvt_e8m0_to_bf16raw(uint8_t x) {
  // Code zero is a power of two, represented by a BF16 subnormal.
  return {uint16_t(x == 255 ? 0x7fff : x == 0 ? 0x0040 : x << 7)};
}
static inline __nv_bfloat162_raw __nv_cvt_e8m0x2_to_bf162raw(uint16_t x) {
  return {__nv_cvt_e8m0_to_bf16raw(x).x, __nv_cvt_e8m0_to_bf16raw(x >> 8).x};
}
static inline __half_raw __nv_cvt_ue5m3_to_halfraw(uint8_t x) {
  // Only 248 through 254 overflow to positive infinity.
  return {uint16_t(x == 255 ? 0x7fff : x >= 248 ? 0x7c00 : x << 7)};
}
static inline __half2_raw __nv_cvt_ue5m3x2_to_halfraw2(uint16_t x) {
  return {__nv_cvt_ue5m3_to_halfraw(x).x, __nv_cvt_ue5m3_to_halfraw(x >> 8).x};
}
static inline __nv_bfloat16_raw __nv_cvt_ue5m3_to_bf16raw(uint8_t x) {
  if (x == 255) return {0x7fff};
  return {emu::small_float::expand<7>(x, {5, 3})};
}
static inline __nv_bfloat162_raw __nv_cvt_ue5m3x2_to_bf162raw(uint16_t x) {
  return {__nv_cvt_ue5m3_to_bf16raw(x).x, __nv_cvt_ue5m3_to_bf16raw(x >> 8).x};
}

// Narrowing
namespace emu::small_float {

// Feed the unsigned magnitude to the finite grid, then interpret reserved
// codes and restore the sign. E5M2's first overflow code represents infinity.
template <unsigned E, unsigned M>
inline uint8_t signed8(uint64_t x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  constexpr uint64_t inf = ((uint64_t(1) << E) - 1) << M;
  const uint64_t mag = x & ((uint64_t(1) << (M + E)) - 1);
  const unsigned sign = unsigned(x >> (M + E)) << 7;
  const bool e5 = kind == __NV_E5M2;
  if (mag > inf) {
    // CUDA 13.5 converts double directly. Other sources canonicalize first.
    if (M != 52) return 127;
    return sign | (e5 ? 126u | unsigned((mag >> (M - 2)) & 1) : 127u);
  }
  const unsigned limit = e5 ? 123 : 126;
  unsigned code = narrow<E, M>(mag, e5 ? Format{5, 2} : Format{4, 3}, cudaRoundNearest);
  if (code > limit) code = sat == __NV_NOSAT ? limit + 1 : limit;
  return sign | code;
}

template <unsigned E, unsigned M>
inline uint8_t ue5m3(uint64_t x, __nv_saturation_t sat, cudaRoundMode mode) {
  constexpr uint64_t inf = ((uint64_t(1) << E) - 1) << M;
  const uint64_t mag = x & ((uint64_t(1) << (M + E)) - 1);
  if (mag > inf) return 255;
  if (mag == inf) return sat == __NV_NOSAT ? 255 : 254;
  // CUDA 13.5 uses nearest-even for unrecognized UE5M3 rounding codes.
  using RoundBits = std::make_unsigned_t<std::underlying_type_t<cudaRoundMode>>;
  if (bits<RoundBits>(mode) > cudaRoundMinInf)
    mode = cudaRoundNearest;
  unsigned code = narrow<E, M>(mag, {5, 3}, mode);
  if (code == 255 && (sat != __NV_NOSAT || mode == cudaRoundZero || mode == cudaRoundMinInf))
    return 254;
  return code;
}

// E8M0 has no zero. Code 0 is 2^-127 and 255 is NaN. Even when
// the input is subnormal the first midpoint is at 3 * 2^-128.
template <unsigned E, unsigned M>
inline uint8_t e8m0(uint64_t x, __nv_saturation_t sat, cudaRoundMode mode) {
  constexpr unsigned max_exp = (1u << E) - 1;
  constexpr uint64_t unit = uint64_t(1) << M;
  const unsigned field = (x >> M) & max_exp;
  const uint64_t frac = x & (unit - 1);
  const unsigned top = sat == __NV_NOSAT ? 255 : 254;
  if (field == max_exp) return frac ? 255 : top;
  // CUDA documents round-up as the defensive fallback for an unknown mode.
  using RoundBits = std::make_unsigned_t<std::underlying_type_t<cudaRoundMode>>;
  if (bits<RoundBits>(mode) > cudaRoundMinInf)
    mode = cudaRoundPosInf;
  const bool up = mode == cudaRoundPosInf, nearest = mode == cudaRoundNearest;
  if (E == 8 && !field) return up ? frac > unit / 2 : nearest && frac >= 3 * (unit / 4);
  const int base = int(field) - int(max_exp / 2) + 127;
  if (base < 0) return 0;
  if (base > 254) return up || nearest ? top : 254;
  unsigned code = base + (up ? frac != 0 : nearest && frac >= unit / 2);
  return code > top ? top : code;
}

}  // namespace emu::small_float

static inline uint8_t __nv_cvt_double_to_fp8(double x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return emu::small_float::signed8<11, 52>(emu::bits<uint64_t>(x), sat, kind);
}
static inline uint16_t __nv_cvt_double2_to_fp8x2(double2 x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return __nv_cvt_double_to_fp8(x.x, sat, kind) |
         (__nv_cvt_double_to_fp8(x.y, sat, kind) << 8);
}

static inline uint8_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return emu::small_float::signed8<8, 23>(emu::bits<uint32_t>(x), sat, kind);
}
static inline uint16_t __nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return __nv_cvt_float_to_fp8(x.x, sat, kind) |
         (__nv_cvt_float_to_fp8(x.y, sat, kind) << 8);
}

static inline uint8_t __nv_cvt_halfraw_to_fp8(__half_raw x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return emu::small_float::signed8<5, 10>(x.x, sat, kind);
}
static inline uint16_t __nv_cvt_halfraw2_to_fp8x2(__half2_raw x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return __nv_cvt_halfraw_to_fp8(__half_raw{x.x}, sat, kind) |
         (__nv_cvt_halfraw_to_fp8(__half_raw{x.y}, sat, kind) << 8);
}

static inline uint8_t __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return emu::small_float::signed8<8, 7>(x.x, sat, kind);
}
static inline uint16_t __nv_cvt_bfloat16raw2_to_fp8x2(__nv_bfloat162_raw x, __nv_saturation_t sat, __nv_fp8_interpretation_t kind) {
  return __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.x}, sat, kind) |
         (__nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.y}, sat, kind) << 8);
}

static inline uint8_t __nv_cvt_double_to_e8m0(double x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::e8m0<11, 52>(emu::bits<uint64_t>(x), sat, mode);
}
static inline uint16_t __nv_cvt_double2_to_e8m0x2(double2 x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_double_to_e8m0(x.x, sat, mode) |
         (__nv_cvt_double_to_e8m0(x.y, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_float_to_e8m0(float x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::e8m0<8, 23>(emu::bits<uint32_t>(x), sat, mode);
}
static inline uint16_t __nv_cvt_float2_to_e8m0x2(float2 x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_float_to_e8m0(x.x, sat, mode) |
         (__nv_cvt_float_to_e8m0(x.y, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::e8m0<8, 7>(x.x, sat, mode);
}
static inline uint16_t __nv_cvt_bfloat162raw_to_e8m0x2(__nv_bfloat162_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw{x.x}, sat, mode) |
         (__nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw{x.y}, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_double_to_ue5m3(double x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::ue5m3<11, 52>(emu::bits<uint64_t>(x), sat, mode);
}
static inline uint16_t __nv_cvt_double2_to_ue5m3x2(double2 x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_double_to_ue5m3(x.x, sat, mode) |
         (__nv_cvt_double_to_ue5m3(x.y, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_float_to_ue5m3(float x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::ue5m3<8, 23>(emu::bits<uint32_t>(x), sat, mode);
}
static inline uint16_t __nv_cvt_float2_to_ue5m3x2(float2 x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_float_to_ue5m3(x.x, sat, mode) |
         (__nv_cvt_float_to_ue5m3(x.y, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_halfraw_to_ue5m3(__half_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::ue5m3<5, 10>(x.x, sat, mode);
}
static inline uint16_t __nv_cvt_half2raw_to_ue5m3x2(__half2_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_halfraw_to_ue5m3(__half_raw{x.x}, sat, mode) |
         (__nv_cvt_halfraw_to_ue5m3(__half_raw{x.y}, sat, mode) << 8);
}

static inline uint8_t __nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return emu::small_float::ue5m3<8, 7>(x.x, sat, mode);
}
static inline uint16_t __nv_cvt_bfloat162raw_to_ue5m3x2(__nv_bfloat162_raw x, __nv_saturation_t sat, cudaRoundMode mode) {
  return __nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw{x.x}, sat, mode) |
         (__nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw{x.y}, sat, mode) << 8);
}

// One E5M2 value occupies all eight bits (0x7C/0xFC are +/-Inf; 0x7D..0x7F
// and 0xFD..0xFF are NaN). A default-initialized object leaves its storage
// untouched, while value initialization zeroes the byte.
struct __nv_fp8_e5m2 {
  __nv_fp8_storage_t __x;
  __nv_fp8_e5m2() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8_e5m2(__half x)
      : __x(__nv_cvt_halfraw_to_fp8({__half_as_ushort(x)}, __NV_SATFINITE, __NV_E5M2)) {}
  explicit __nv_fp8_e5m2(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_fp8({__bfloat16_as_ushort(x)}, __NV_SATFINITE, __NV_E5M2)) {}
  explicit __nv_fp8_e5m2(float x) : __x(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2)) {}
  explicit __nv_fp8_e5m2(double x) : __x(__nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E5M2)) {}

  explicit __nv_fp8_e5m2(short x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(int x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(long x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(long long x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(unsigned short x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(unsigned x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(unsigned long x) : __nv_fp8_e5m2(float(x)) {}
  explicit __nv_fp8_e5m2(unsigned long long x) : __nv_fp8_e5m2(float(x)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_fp8_to_halfraw(__x, __NV_E5M2).x); }
  explicit operator __nv_bfloat16() const {
    return __ushort_as_bfloat16(__nv_cvt_fp8_to_bf16raw(__x, __NV_E5M2).x);
  }
  explicit operator float() const { return __half2float(static_cast<__half>(*this)); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator bool() const { return (__x & 0x7Fu) != 0u; }

  explicit operator unsigned char() const {
    if ((__x & 0x7Fu) > 0x7Cu) return 0u;
    const float f = static_cast<float>(*this);
    if (f > 255.0f) return 255u;
    if (f < 0.0f) return 0u;
    return static_cast<unsigned char>(f);
  }
  explicit operator signed char() const {
    if ((__x & 0x7Fu) > 0x7Cu) return 0;
    const float f = static_cast<float>(*this);
    if (f > 127.0f) return 127;
    if (f < -128.0f) return -128;
    return static_cast<signed char>(f);
  }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<signed char>(*this))
                        : static_cast<char>(static_cast<unsigned char>(*this));
  }
  explicit operator unsigned short() const { return __half2ushort_rz(static_cast<__half>(*this)); }
  explicit operator unsigned() const { return __half2uint_rz(static_cast<__half>(*this)); }
  explicit operator unsigned long() const {
    return sizeof(unsigned long) == sizeof(unsigned long long)
               ? static_cast<unsigned long>(__half2ull_rz(static_cast<__half>(*this)))
               : static_cast<unsigned long>(__half2uint_rz(static_cast<__half>(*this)));
  }
  explicit operator unsigned long long() const { return __half2ull_rz(static_cast<__half>(*this)); }
  explicit operator short() const { return __half2short_rz(static_cast<__half>(*this)); }
  explicit operator int() const { return __half2int_rz(static_cast<__half>(*this)); }
  explicit operator long() const {
    return sizeof(long) == sizeof(long long) ? static_cast<long>(__half2ll_rz(static_cast<__half>(*this)))
                                             : static_cast<long>(__half2int_rz(static_cast<__half>(*this)));
  }
  explicit operator long long() const { return __half2ll_rz(static_cast<__half>(*this)); }
#endif
#endif
};

// One E8M0 scale factor occupies eight bits: 0..254 represent 2^-127..2^127,
// and 0xFF is NaN. Constructors use __NV_SATFINITE with cudaRoundPosInf;
// all values are non-zero so operator bool() always returns true.
struct __nv_fp8_e8m0 {
  __nv_fp8_storage_t __x;
  __nv_fp8_e8m0() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8_e8m0(__half x) : __x(__nv_cvt_float_to_e8m0(__half2float(x), __NV_SATFINITE, cudaRoundPosInf)) {}
  explicit __nv_fp8_e8m0(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_e8m0({__bfloat16_as_ushort(x)}, __NV_SATFINITE, cudaRoundPosInf)) {}
  explicit __nv_fp8_e8m0(float x) : __x(__nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf)) {}
  explicit __nv_fp8_e8m0(double x) : __x(__nv_cvt_double_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf)) {}

  explicit __nv_fp8_e8m0(unsigned short x) : __nv_fp8_e8m0(static_cast<float>(x)) {}
  explicit __nv_fp8_e8m0(unsigned x) : __nv_fp8_e8m0(static_cast<double>(x)) {}
  explicit __nv_fp8_e8m0(unsigned long long x) {
    const __nv_bfloat16 rn = __ull2bfloat16_rn(x);
    __nv_bfloat16_raw rn_raw{__bfloat16_as_ushort(rn)};
    if (__bfloat162ull_rz(rn) < x) rn_raw.x++;
    __x = __nv_cvt_bfloat16raw_to_e8m0(rn_raw, __NV_SATFINITE, cudaRoundPosInf);
  }
  explicit __nv_fp8_e8m0(unsigned long x) : __nv_fp8_e8m0(static_cast<unsigned long long>(x)) {}

  explicit __nv_fp8_e8m0(short x) : __nv_fp8_e8m0(static_cast<float>(x)) {}
  explicit __nv_fp8_e8m0(int x) : __nv_fp8_e8m0(static_cast<double>(x)) {}
  explicit __nv_fp8_e8m0(long long x) {
    const __nv_bfloat16 rn = __ll2bfloat16_rn(x);
    __nv_bfloat16_raw rn_raw{__bfloat16_as_ushort(rn)};
    const long long back_int = __bfloat162ll_rz(rn);
    if ((x > 0 && back_int < x) || (x < 0 && back_int > x)) rn_raw.x++;
    __x = __nv_cvt_bfloat16raw_to_e8m0(rn_raw, __NV_SATFINITE, cudaRoundPosInf);
  }
  explicit __nv_fp8_e8m0(long x) : __nv_fp8_e8m0(static_cast<long long>(x)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float() const { return __bfloat162float(static_cast<__nv_bfloat16>(*this)); }
  explicit operator __nv_bfloat16() const { return __ushort_as_bfloat16(__nv_cvt_e8m0_to_bf16raw(__x).x); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator __half() const { return __float2half_rn(static_cast<float>(*this)); }
  explicit operator bool() const { return true; }

  explicit operator unsigned char() const {
    if (__x == 0xFFu) return 0u;
    const float f = static_cast<float>(*this);
    if (f > 255.0f) return 255u;
    return static_cast<unsigned char>(f);
  }
  explicit operator signed char() const {
    if (__x == 0xFFu) return 0;
    const float f = static_cast<float>(*this);
    if (f > 127.0f) return 127;
    return static_cast<signed char>(f);
  }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<signed char>(*this))
                        : static_cast<char>(static_cast<unsigned char>(*this));
  }
  explicit operator unsigned short() const { return __bfloat162ushort_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator unsigned() const { return __bfloat162uint_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator unsigned long() const {
    return sizeof(unsigned long) == sizeof(unsigned long long)
               ? static_cast<unsigned long>(__bfloat162ull_rz(static_cast<__nv_bfloat16>(*this)))
               : static_cast<unsigned long>(__bfloat162uint_rz(static_cast<__nv_bfloat16>(*this)));
  }
  explicit operator unsigned long long() const { return __bfloat162ull_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator short() const { return __bfloat162short_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator int() const { return __bfloat162int_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator long() const {
    return sizeof(long) == sizeof(long long) ? static_cast<long>(__bfloat162ll_rz(static_cast<__nv_bfloat16>(*this)))
                                             : static_cast<long>(__bfloat162int_rz(static_cast<__nv_bfloat16>(*this)));
  }
  explicit operator long long() const { return __bfloat162ll_rz(static_cast<__nv_bfloat16>(*this)); }
#endif
#endif
};

// One UE5M3 unsigned value occupies all eight bits (5 exponent, 3 mantissa,
// no sign bit, no infinity, 0x00 = +0.0, 0xFE = 114688.0, 0xFF = NaN).
// A default-initialized object leaves its storage untouched, while value
// initialization zeroes the byte.
struct alignas(1) __nv_fp8_ue5m3 {
  __nv_fp8_storage_t __x;
  __nv_fp8_ue5m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8_ue5m3(__half x)
      : __x(__nv_cvt_halfraw_to_ue5m3({__half_as_ushort(x)}, __NV_SATFINITE, cudaRoundNearest)) {}
  explicit __nv_fp8_ue5m3(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_ue5m3({__bfloat16_as_ushort(x)}, __NV_SATFINITE, cudaRoundNearest)) {}
  explicit __nv_fp8_ue5m3(float x) : __x(__nv_cvt_float_to_ue5m3(x, __NV_SATFINITE, cudaRoundNearest)) {}
  explicit __nv_fp8_ue5m3(double x) : __x(__nv_cvt_double_to_ue5m3(x, __NV_SATFINITE, cudaRoundNearest)) {}

  explicit __nv_fp8_ue5m3(unsigned short x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(unsigned x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(unsigned long x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(unsigned long long x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(short x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(int x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(long x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}
  explicit __nv_fp8_ue5m3(long long x) : __nv_fp8_ue5m3(static_cast<float>(x)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float() const { return __bfloat162float(static_cast<__nv_bfloat16>(*this)); }
  explicit operator __nv_bfloat16() const { return __ushort_as_bfloat16(__nv_cvt_ue5m3_to_bf16raw(__x).x); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_ue5m3_to_halfraw(__x).x); }
  explicit operator bool() const { return __x != 0u; }

  explicit operator unsigned char() const {
    if (__x == 0xFFu) return 0u;
    const float f = static_cast<float>(*this);
    if (f > 255.0f) return 255u;
    return static_cast<unsigned char>(f);
  }
  explicit operator signed char() const {
    if (__x == 0xFFu) return 0;
    const float f = static_cast<float>(*this);
    if (f > 127.0f) return 127;
    return static_cast<signed char>(f);
  }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<signed char>(*this))
                        : static_cast<char>(static_cast<unsigned char>(*this));
  }
  explicit operator unsigned short() const { return __bfloat162ushort_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator unsigned() const { return __bfloat162uint_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator unsigned long() const {
    return sizeof(unsigned long) == sizeof(unsigned long long)
               ? static_cast<unsigned long>(__bfloat162ull_rz(static_cast<__nv_bfloat16>(*this)))
               : static_cast<unsigned long>(__bfloat162uint_rz(static_cast<__nv_bfloat16>(*this)));
  }
  explicit operator unsigned long long() const { return __bfloat162ull_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator short() const { return __bfloat162short_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator int() const { return __bfloat162int_rz(static_cast<__nv_bfloat16>(*this)); }
  explicit operator long() const {
    return sizeof(long) == sizeof(long long) ? static_cast<long>(__bfloat162ll_rz(static_cast<__nv_bfloat16>(*this)))
                                             : static_cast<long>(__bfloat162int_rz(static_cast<__nv_bfloat16>(*this)));
  }
  explicit operator long long() const { return __bfloat162ll_rz(static_cast<__nv_bfloat16>(*this)); }
#endif
#endif
};

// One E4M3 value occupies all eight bits (0x7F and 0xFF are NaN; no Inf).
// A default-initialized object leaves its storage untouched, while value
// initialization zeroes the byte.
struct __nv_fp8_e4m3 {
  __nv_fp8_storage_t __x;
  __nv_fp8_e4m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8_e4m3(__half x)
      : __x(__nv_cvt_halfraw_to_fp8({__half_as_ushort(x)}, __NV_SATFINITE, __NV_E4M3)) {}
  explicit __nv_fp8_e4m3(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_fp8({__bfloat16_as_ushort(x)}, __NV_SATFINITE, __NV_E4M3)) {}
  explicit __nv_fp8_e4m3(float x) : __x(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) {}
  explicit __nv_fp8_e4m3(double x) : __x(__nv_cvt_double_to_fp8(x, __NV_SATFINITE, __NV_E4M3)) {}

  explicit __nv_fp8_e4m3(short x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(int x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(long x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(long long x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(unsigned short x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(unsigned x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(unsigned long x) : __nv_fp8_e4m3(float(x)) {}
  explicit __nv_fp8_e4m3(unsigned long long x) : __nv_fp8_e4m3(float(x)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_fp8_to_halfraw(__x, __NV_E4M3).x); }
  explicit operator __nv_bfloat16() const {
    return __ushort_as_bfloat16(__nv_cvt_fp8_to_bf16raw(__x, __NV_E4M3).x);
  }
  explicit operator float() const { return __half2float(static_cast<__half>(*this)); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator bool() const { return (__x & 0x7Fu) != 0u; }

  explicit operator unsigned char() const {
    if ((__x & 0x7Fu) == 0x7Fu) return 0u;
    const float f = static_cast<float>(*this);
    if (f > 255.0f) return 255u;
    if (f < 0.0f) return 0u;
    return static_cast<unsigned char>(f);
  }
  explicit operator signed char() const {
    if ((__x & 0x7Fu) == 0x7Fu) return 0;
    const float f = static_cast<float>(*this);
    if (f > 127.0f) return 127;
    if (f < -128.0f) return -128;
    return static_cast<signed char>(f);
  }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<signed char>(*this))
                        : static_cast<char>(static_cast<unsigned char>(*this));
  }
  explicit operator unsigned short() const { return __half2ushort_rz(static_cast<__half>(*this)); }
  explicit operator unsigned() const { return __half2uint_rz(static_cast<__half>(*this)); }
  explicit operator unsigned long() const {
    return sizeof(unsigned long) == sizeof(unsigned long long)
               ? static_cast<unsigned long>(__half2ull_rz(static_cast<__half>(*this)))
               : static_cast<unsigned long>(__half2uint_rz(static_cast<__half>(*this)));
  }
  explicit operator unsigned long long() const { return __half2ull_rz(static_cast<__half>(*this)); }
  explicit operator short() const { return __half2short_rz(static_cast<__half>(*this)); }
  explicit operator int() const { return __half2int_rz(static_cast<__half>(*this)); }
  explicit operator long() const {
    return sizeof(long) == sizeof(long long) ? static_cast<long>(__half2ll_rz(static_cast<__half>(*this)))
                                             : static_cast<long>(__half2int_rz(static_cast<__half>(*this)));
  }
  explicit operator long long() const { return __half2ll_rz(static_cast<__half>(*this)); }
#endif
#endif
};

// Two E5M2 values packed into two bytes: low byte holds lane x, high byte
// holds lane y. A default-initialized object leaves its storage untouched,
// while value initialization zeroes both bytes.
struct alignas(2) __nv_fp8x2_e5m2 {
  __nv_fp8x2_storage_t __x;
  __nv_fp8x2_e5m2() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x2_e5m2(__half2 x)
      : __x(__nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_SATFINITE, __NV_E5M2)) {}
  explicit __nv_fp8x2_e5m2(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat16raw2_to_fp8x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_SATFINITE,
                                           __NV_E5M2)) {}
  explicit __nv_fp8x2_e5m2(float2 x) : __x(__nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E5M2)) {}
  explicit __nv_fp8x2_e5m2(double2 x) : __x(__nv_cvt_double2_to_fp8x2(x, __NV_SATFINITE, __NV_E5M2)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(__x, __NV_E5M2);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_fp8x2_to_bf162raw(__x, __NV_E5M2);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __half2 h = static_cast<__half2>(*this);
    return float2{__half2float(h.x), __half2float(h.y)};
  }
#endif
#endif
};

// Two E4M3 values packed into two bytes: low byte holds lane x, high byte
// holds lane y. A default-initialized object leaves its storage untouched,
// while value initialization zeroes both bytes.
struct alignas(2) __nv_fp8x2_e4m3 {
  __nv_fp8x2_storage_t __x;
  __nv_fp8x2_e4m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x2_e4m3(__half2 x)
      : __x(__nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_SATFINITE, __NV_E4M3)) {}
  explicit __nv_fp8x2_e4m3(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat16raw2_to_fp8x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_SATFINITE,
                                           __NV_E4M3)) {}
  explicit __nv_fp8x2_e4m3(float2 x) : __x(__nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3)) {}
  explicit __nv_fp8x2_e4m3(double2 x) : __x(__nv_cvt_double2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(__x, __NV_E4M3);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_fp8x2_to_bf162raw(__x, __NV_E4M3);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __half2 h = static_cast<__half2>(*this);
    return float2{__half2float(h.x), __half2float(h.y)};
  }
#endif
#endif
};

// Two E8M0 scale factors packed into two bytes: low byte holds lane x, high
// byte holds lane y. All four constructors saturate to finite powers of two
// with cudaRoundPosInf; widening flows through BF16 -> float -> half.
struct alignas(2) __nv_fp8x2_e8m0 {
  __nv_fp8x2_storage_t __x;
  __nv_fp8x2_e8m0() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x2_e8m0(__half2 x)
      : __x(__nv_cvt_float2_to_e8m0x2(float2{__half2float(x.x), __half2float(x.y)}, __NV_SATFINITE, cudaRoundPosInf)) {}
  explicit __nv_fp8x2_e8m0(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat162raw_to_e8m0x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_SATFINITE,
                                            cudaRoundPosInf)) {}
  explicit __nv_fp8x2_e8m0(float2 x) : __x(__nv_cvt_float2_to_e8m0x2(x, __NV_SATFINITE, cudaRoundPosInf)) {}
  explicit __nv_fp8x2_e8m0(double2 x) : __x(__nv_cvt_double2_to_e8m0x2(x, __NV_SATFINITE, cudaRoundPosInf)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_e8m0x2_to_bf162raw(__x);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __nv_bfloat162 b = static_cast<__nv_bfloat162>(*this);
    return float2{__bfloat162float(b.x), __bfloat162float(b.y)};
  }
  explicit operator __half2() const {
    const float2 f = static_cast<float2>(*this);
    return __half2{__float2half_rn(f.x), __float2half_rn(f.y)};
  }
#endif
#endif
};

// Two UE5M3 unsigned values packed into two bytes: low byte holds lane x, high
// byte holds lane y. All four constructors saturate to finite values with
// cudaRoundNearest; widening uses BF16 -> float2 and direct UE5M3x2 -> half2.
struct alignas(2) __nv_fp8x2_ue5m3 {
  __nv_fp8x2_storage_t __x;
  __nv_fp8x2_ue5m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x2_ue5m3(__half2 x)
      : __x(__nv_cvt_half2raw_to_ue5m3x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_SATFINITE,
                                         cudaRoundNearest)) {}
  explicit __nv_fp8x2_ue5m3(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat162raw_to_ue5m3x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_SATFINITE,
                                             cudaRoundNearest)) {}
  explicit __nv_fp8x2_ue5m3(float2 x) : __x(__nv_cvt_float2_to_ue5m3x2(x, __NV_SATFINITE, cudaRoundNearest)) {}
  explicit __nv_fp8x2_ue5m3(double2 x) : __x(__nv_cvt_double2_to_ue5m3x2(x, __NV_SATFINITE, cudaRoundNearest)) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_ue5m3x2_to_bf162raw(__x);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __nv_bfloat162 b = static_cast<__nv_bfloat162>(*this);
    return float2{__bfloat162float(b.x), __bfloat162float(b.y)};
  }
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_ue5m3x2_to_halfraw2(__x);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
#endif
#endif
};

// Four E4M3 values packed into four bytes: bytes 0..3 hold lanes x, y, z, w.
// A default-initialized object leaves its storage untouched, while value
// initialization zeroes all four bytes.
struct alignas(4) __nv_fp8x4_e4m3 {
  __nv_fp8x4_storage_t __x;
  __nv_fp8x4_e4m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x4_e4m3(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                              __NV_SATFINITE, __NV_E4M3))
             << 16))) {}
  explicit __nv_fp8x4_e4m3(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_bfloat16raw2_to_fp8x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_SATFINITE,
                                           __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_bfloat16raw2_to_fp8x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_SATFINITE, __NV_E4M3))
             << 16))) {}
  explicit __nv_fp8x4_e4m3(float4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_float2_to_fp8x2(float2{f.x, f.y}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(float2{f.z, f.w}, __NV_SATFINITE, __NV_E4M3)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp8x4_e4m3(double4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E4M3)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp8x4_e4m3(double4_16a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E4M3)) << 16))) {}
  explicit __nv_fp8x4_e4m3(double4_32a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E4M3)) << 16))) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(__x), __NV_E4M3);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(__x >> 16), __NV_E4M3);
    return float4{__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                  __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y))};
  }
#endif
#endif
};

// Four E8M0 scale factors packed into four bytes: bytes 0..3 hold lanes x, y,
// z, w. All six constructors saturate to finite powers of two using
// cudaRoundPosInf; widening flows through BF16 -> float.
struct alignas(4) __nv_fp8x4_e8m0 {
  __nv_fp8x4_storage_t __x;
  __nv_fp8x4_e8m0() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x4_e8m0(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_float2_to_e8m0x2(float2{__half2float(flo.x), __half2float(flo.y)}, __NV_SATFINITE,
                                      cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_e8m0x2(float2{__half2float(fhi.x), __half2float(fhi.y)},
                                                             __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}
  explicit __nv_fp8x4_e8m0(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_bfloat162raw_to_e8m0x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_SATFINITE,
                                            cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_bfloat162raw_to_e8m0x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}
  explicit __nv_fp8x4_e8m0(float4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_float2_to_e8m0x2(float2{f.x, f.y}, __NV_SATFINITE, cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_e8m0x2(float2{f.z, f.w}, __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp8x4_e8m0(double4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_e8m0x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_e8m0x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp8x4_e8m0(double4_16a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_e8m0x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_e8m0x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}
  explicit __nv_fp8x4_e8m0(double4_32a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_e8m0x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundPosInf) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_e8m0x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundPosInf))
             << 16))) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __nv_bfloat162_raw lo = __nv_cvt_e8m0x2_to_bf162raw(static_cast<__nv_fp8x2_storage_t>(__x));
    const __nv_bfloat162_raw hi = __nv_cvt_e8m0x2_to_bf162raw(static_cast<__nv_fp8x2_storage_t>(__x >> 16));
    return float4{__bfloat162float(__ushort_as_bfloat16(lo.x)), __bfloat162float(__ushort_as_bfloat16(lo.y)),
                  __bfloat162float(__ushort_as_bfloat16(hi.x)), __bfloat162float(__ushort_as_bfloat16(hi.y))};
  }
#endif
#endif
};

// Four E5M2 values packed into four bytes: bytes 0..3 hold lanes x, y, z, w.
// A default-initialized object leaves its storage untouched, while value
// initialization zeroes all four bytes.
struct alignas(4) __nv_fp8x4_e5m2 {
  __nv_fp8x4_storage_t __x;
  __nv_fp8x4_e5m2() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x4_e5m2(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_SATFINITE, __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                              __NV_SATFINITE, __NV_E5M2))
             << 16))) {}
  explicit __nv_fp8x4_e5m2(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_bfloat16raw2_to_fp8x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_SATFINITE,
                                           __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_bfloat16raw2_to_fp8x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_SATFINITE, __NV_E5M2))
             << 16))) {}
  explicit __nv_fp8x4_e5m2(float4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_float2_to_fp8x2(float2{f.x, f.y}, __NV_SATFINITE, __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(float2{f.z, f.w}, __NV_SATFINITE, __NV_E5M2)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp8x4_e5m2(double4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E5M2)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp8x4_e5m2(double4_16a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E5M2)) << 16))) {}
  explicit __nv_fp8x4_e5m2(double4_32a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, __NV_E5M2) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, __NV_E5M2)) << 16))) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(__x), __NV_E5M2);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(__x >> 16), __NV_E5M2);
    return float4{__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                  __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y))};
  }
#endif
#endif
};

// Four UE5M3 unsigned values packed into four bytes: bytes 0..3 hold lanes
// x, y, z, w. All six constructors saturate to finite values with
// cudaRoundNearest; widening flows through BF16 -> float4.
struct alignas(4) __nv_fp8x4_ue5m3 {
  __nv_fp8x4_storage_t __x;
  __nv_fp8x4_ue5m3() = default;

#ifndef __CUDA_NO_FP8_CONVERSIONS__
  explicit __nv_fp8x4_ue5m3(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_half2raw_to_ue5m3x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_SATFINITE,
                                         cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_half2raw_to_ue5m3x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                                __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp8x4_ue5m3(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_bfloat162raw_to_ue5m3x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)},
                                             __NV_SATFINITE, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_bfloat162raw_to_ue5m3x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp8x4_ue5m3(float4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_float2_to_ue5m3x2(float2{f.x, f.y}, __NV_SATFINITE, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_ue5m3x2(float2{f.z, f.w}, __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp8x4_ue5m3(double4 f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_ue5m3x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_ue5m3x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp8x4_ue5m3(double4_16a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_ue5m3x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_ue5m3x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp8x4_ue5m3(double4_32a f)
      : __x(static_cast<__nv_fp8x4_storage_t>(
            __nv_cvt_double2_to_ue5m3x2(double2{f.x, f.y}, __NV_SATFINITE, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_ue5m3x2(double2{f.z, f.w}, __NV_SATFINITE, cudaRoundNearest))
             << 16))) {}

#ifndef __CUDA_NO_FP8_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __nv_bfloat162_raw lo = __nv_cvt_ue5m3x2_to_bf162raw(static_cast<__nv_fp8x2_storage_t>(__x));
    const __nv_bfloat162_raw hi = __nv_cvt_ue5m3x2_to_bf162raw(static_cast<__nv_fp8x2_storage_t>(__x >> 16));
    return float4{__bfloat162float(__ushort_as_bfloat16(lo.x)), __bfloat162float(__ushort_as_bfloat16(lo.y)),
                  __bfloat162float(__ushort_as_bfloat16(hi.x)), __bfloat162float(__ushort_as_bfloat16(hi.y))};
  }
#endif
#endif
};

#endif
