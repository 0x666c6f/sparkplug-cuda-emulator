// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_CUDA_FP6_H
#define CUDA_EMU_CUDA_FP6_H

#include "cuda_fp8.h"

// CUDA announces the FP6 types to C++ code that tests for them.
#if defined(__cplusplus)
#define __CUDA_FP6_TYPES_EXIST__
#endif

using __nv_fp6_storage_t = uint8_t;
using __nv_fp6x2_storage_t = uint16_t;
using __nv_fp6x4_storage_t = uint32_t;
enum __nv_fp6_interpretation_t { __NV_E2M3, __NV_E3M2 };

namespace emu::small_float {
inline Format format(__nv_fp6_interpretation_t kind) { return kind == __NV_E3M2 ? Format{3, 2} : Format{2, 3}; }
}  // namespace emu::small_float

static inline __nv_fp6_storage_t __nv_cvt_double_to_fp6(double x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<11, 52>(
      emu::bits<uint64_t>(x), emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp6x2_storage_t __nv_cvt_double2_to_fp6x2(double2 x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_double_to_fp6(x.x, kind, mode);
  return lo | (__nv_cvt_double_to_fp6(x.y, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_float_to_fp6(float x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 23>(
      emu::bits<uint32_t>(x), emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp6x2_storage_t __nv_cvt_float2_to_fp6x2(float2 x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_float_to_fp6(x.x, kind, mode);
  return lo | (__nv_cvt_float_to_fp6(x.y, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_halfraw_to_fp6(__half_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<5, 10>(
      x.x, emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp6x2_storage_t __nv_cvt_halfraw2_to_fp6x2(__half2_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_halfraw_to_fp6(__half_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_halfraw_to_fp6(__half_raw{x.y}, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 7>(
      x.x, emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp6x2_storage_t __nv_cvt_bfloat16raw2_to_fp6x2(__nv_bfloat162_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{x.y}, kind, mode) << 8);
}

static inline __half_raw __nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t x, __nv_fp6_interpretation_t kind) {
  return {emu::small_float::expand<10>(x, emu::small_float::format(kind))};
}
static inline __half2_raw __nv_cvt_fp6x2_to_halfraw2(__nv_fp6x2_storage_t x, __nv_fp6_interpretation_t kind) {
  return {__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x), kind).x, __nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x >> 8), kind).x};
}

static inline __nv_bfloat16_raw __nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t x, __nv_fp6_interpretation_t kind) {
  return {emu::small_float::expand<7>(x, emu::small_float::format(kind))};
}
static inline __nv_bfloat162_raw __nv_cvt_fp6x2_to_bf162raw(__nv_fp6x2_storage_t x, __nv_fp6_interpretation_t kind) {
  return {__nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t(x), kind).x, __nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t(x >> 8), kind).x};
}

// One E2M3 value occupies the low six bits. A default-initialized object
// leaves its storage untouched, while value initialization zeroes the byte.
struct __nv_fp6_e2m3 {
  __nv_fp6_storage_t __x;
  __nv_fp6_e2m3() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6_e2m3(__half x)
      : __x(__nv_cvt_halfraw_to_fp6({__half_as_ushort(x)}, __NV_E2M3, cudaRoundNearest)) {}
  explicit __nv_fp6_e2m3(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_fp6({__bfloat16_as_ushort(x)}, __NV_E2M3, cudaRoundNearest)) {}
  explicit __nv_fp6_e2m3(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E2M3, cudaRoundNearest)) {}
  explicit __nv_fp6_e2m3(double x) : __x(__nv_cvt_double_to_fp6(x, __NV_E2M3, cudaRoundNearest)) {}

  explicit __nv_fp6_e2m3(short x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(int x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(long x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(long long x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(unsigned short x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(unsigned x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(unsigned long x) : __nv_fp6_e2m3(float(x)) {}
  explicit __nv_fp6_e2m3(unsigned long long x) : __nv_fp6_e2m3(float(x)) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_fp6_to_halfraw(__x, __NV_E2M3).x); }
  explicit operator __nv_bfloat16() const {
    return __ushort_as_bfloat16(__nv_cvt_fp6_to_bf16raw(__x, __NV_E2M3).x);
  }
  explicit operator float() const { return __half2float(static_cast<__half>(*this)); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator bool() const { return (__x & 0x1Fu) != 0u; }

  // Every finite E2M3 magnitude is at most 7.5. Truncate once toward
  // zero and clamp negative results before converting to unsigned.
  explicit operator int() const { return static_cast<int>(static_cast<float>(*this)); }
  explicit operator unsigned() const { return (__x & 0x20u) ? 0u : static_cast<unsigned>(static_cast<int>(*this)); }
  explicit operator signed char() const { return static_cast<int>(*this); }
  explicit operator short() const { return static_cast<int>(*this); }
  explicit operator long() const { return static_cast<int>(*this); }
  explicit operator long long() const { return static_cast<int>(*this); }
  explicit operator unsigned char() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned short() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned long() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned long long() const { return static_cast<unsigned>(*this); }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<int>(*this)) : static_cast<char>(static_cast<unsigned>(*this));
  }
#endif
#endif
};

// One E3M2 value occupies the low six bits. A default-initialized object
// leaves its storage untouched, while value initialization zeroes the byte.
struct __nv_fp6_e3m2 {
  __nv_fp6_storage_t __x;
  __nv_fp6_e3m2() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6_e3m2(__half x)
      : __x(__nv_cvt_halfraw_to_fp6({__half_as_ushort(x)}, __NV_E3M2, cudaRoundNearest)) {}
  explicit __nv_fp6_e3m2(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_fp6({__bfloat16_as_ushort(x)}, __NV_E3M2, cudaRoundNearest)) {}
  explicit __nv_fp6_e3m2(float x) : __x(__nv_cvt_float_to_fp6(x, __NV_E3M2, cudaRoundNearest)) {}
  explicit __nv_fp6_e3m2(double x) : __x(__nv_cvt_double_to_fp6(x, __NV_E3M2, cudaRoundNearest)) {}

  explicit __nv_fp6_e3m2(short x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(int x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(long x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(long long x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(unsigned short x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(unsigned x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(unsigned long x) : __nv_fp6_e3m2(float(x)) {}
  explicit __nv_fp6_e3m2(unsigned long long x) : __nv_fp6_e3m2(float(x)) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_fp6_to_halfraw(__x, __NV_E3M2).x); }
  explicit operator __nv_bfloat16() const {
    return __ushort_as_bfloat16(__nv_cvt_fp6_to_bf16raw(__x, __NV_E3M2).x);
  }
  explicit operator float() const { return __half2float(static_cast<__half>(*this)); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator bool() const { return (__x & 0x1Fu) != 0u; }

  // Every finite E3M2 magnitude is at most 28. Truncate once toward
  // zero and clamp negative results before converting to unsigned.
  explicit operator int() const { return static_cast<int>(static_cast<float>(*this)); }
  explicit operator unsigned() const { return (__x & 0x20u) ? 0u : static_cast<unsigned>(static_cast<int>(*this)); }
  explicit operator signed char() const { return static_cast<int>(*this); }
  explicit operator short() const { return static_cast<int>(*this); }
  explicit operator long() const { return static_cast<int>(*this); }
  explicit operator long long() const { return static_cast<int>(*this); }
  explicit operator unsigned char() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned short() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned long() const { return static_cast<unsigned>(*this); }
  explicit operator unsigned long long() const { return static_cast<unsigned>(*this); }
  explicit operator char() const {
    return char(-1) < 0 ? static_cast<char>(static_cast<int>(*this)) : static_cast<char>(static_cast<unsigned>(*this));
  }
#endif
#endif
};

// Two E3M2 values packed into two bytes: low byte holds lane x (bits 0..5),
// high byte holds lane y (bits 8..13). A default-initialized object leaves its
// storage untouched, while value initialization zeroes both bytes.
struct alignas(2) __nv_fp6x2_e3m2 {
  __nv_fp6x2_storage_t __x;
  __nv_fp6x2_e3m2() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6x2_e3m2(__half2 x)
      : __x(__nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_E3M2, cudaRoundNearest)) {}
  explicit __nv_fp6x2_e3m2(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat16raw2_to_fp6x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_E3M2,
                                           cudaRoundNearest)) {}
  explicit __nv_fp6x2_e3m2(float2 x) : __x(__nv_cvt_float2_to_fp6x2(x, __NV_E3M2, cudaRoundNearest)) {}
  explicit __nv_fp6x2_e3m2(double2 x) : __x(__nv_cvt_double2_to_fp6x2(x, __NV_E3M2, cudaRoundNearest)) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_fp6x2_to_halfraw2(__x, __NV_E3M2);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_fp6x2_to_bf162raw(__x, __NV_E3M2);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __half2 h = static_cast<__half2>(*this);
    return float2{__half2float(h.x), __half2float(h.y)};
  }
#endif
#endif
};

// Two E2M3 values packed into two bytes: low byte holds lane x (bits 0..5),
// high byte holds lane y (bits 8..13). A default-initialized object leaves its
// storage untouched, while value initialization zeroes both bytes.
struct alignas(2) __nv_fp6x2_e2m3 {
  __nv_fp6x2_storage_t __x;
  __nv_fp6x2_e2m3() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6x2_e2m3(__half2 x)
      : __x(__nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_E2M3, cudaRoundNearest)) {}
  explicit __nv_fp6x2_e2m3(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat16raw2_to_fp6x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_E2M3,
                                           cudaRoundNearest)) {}
  explicit __nv_fp6x2_e2m3(float2 x) : __x(__nv_cvt_float2_to_fp6x2(x, __NV_E2M3, cudaRoundNearest)) {}
  explicit __nv_fp6x2_e2m3(double2 x) : __x(__nv_cvt_double2_to_fp6x2(x, __NV_E2M3, cudaRoundNearest)) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_fp6x2_to_halfraw2(__x, __NV_E2M3);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_fp6x2_to_bf162raw(__x, __NV_E2M3);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __half2 h = static_cast<__half2>(*this);
    return float2{__half2float(h.x), __half2float(h.y)};
  }
#endif
#endif
};

// Four E3M2 values packed into four bytes: bytes 0..3 hold lanes x, y, z, w
// (each using bits 0..5). A default-initialized object leaves its storage
// untouched, while value initialization zeroes all four bytes.
struct alignas(4) __nv_fp6x4_e3m2 {
  __nv_fp6x4_storage_t __x;
  __nv_fp6x4_e3m2() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6x4_e3m2(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_E3M2,
                                       cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                              __NV_E3M2, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e3m2(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_bfloat16raw2_to_fp6x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_E3M2,
                                           cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_bfloat16raw2_to_fp6x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_E3M2, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e3m2(float4 f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_float2_to_fp6x2(float2{f.x, f.y}, __NV_E3M2, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_fp6x2(float2{f.z, f.w}, __NV_E3M2, cudaRoundNearest)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp6x4_e3m2(double4 f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E3M2, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E3M2, cudaRoundNearest))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp6x4_e3m2(double4_16a f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E3M2, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E3M2, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e3m2(double4_32a f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E3M2, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E3M2, cudaRoundNearest))
             << 16))) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __half2_raw lo = __nv_cvt_fp6x2_to_halfraw2(static_cast<__nv_fp6x2_storage_t>(__x), __NV_E3M2);
    const __half2_raw hi = __nv_cvt_fp6x2_to_halfraw2(static_cast<__nv_fp6x2_storage_t>(__x >> 16), __NV_E3M2);
    return float4{__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                  __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y))};
  }
#endif
#endif
};

// Four E2M3 values packed into four bytes: bytes 0..3 hold lanes x, y, z, w
// (each using bits 0..5). A default-initialized object leaves its storage
// untouched, while value initialization zeroes all four bytes.
struct alignas(4) __nv_fp6x4_e2m3 {
  __nv_fp6x4_storage_t __x;
  __nv_fp6x4_e2m3() = default;

#ifndef __CUDA_NO_FP6_CONVERSIONS__
  explicit __nv_fp6x4_e2m3(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_E2M3,
                                       cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp6x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                              __NV_E2M3, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e2m3(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_bfloat16raw2_to_fp6x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_E2M3,
                                           cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_bfloat16raw2_to_fp6x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_E2M3, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e2m3(float4 f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_float2_to_fp6x2(float2{f.x, f.y}, __NV_E2M3, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_float2_to_fp6x2(float2{f.z, f.w}, __NV_E2M3, cudaRoundNearest)) << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp6x4_e2m3(double4 f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E2M3, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E2M3, cudaRoundNearest))
             << 16))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp6x4_e2m3(double4_16a f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E2M3, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E2M3, cudaRoundNearest))
             << 16))) {}
  explicit __nv_fp6x4_e2m3(double4_32a f)
      : __x(static_cast<__nv_fp6x4_storage_t>(
            __nv_cvt_double2_to_fp6x2(double2{f.x, f.y}, __NV_E2M3, cudaRoundNearest) |
            (static_cast<uint32_t>(__nv_cvt_double2_to_fp6x2(double2{f.z, f.w}, __NV_E2M3, cudaRoundNearest))
             << 16))) {}

#ifndef __CUDA_NO_FP6_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __half2_raw lo = __nv_cvt_fp6x2_to_halfraw2(static_cast<__nv_fp6x2_storage_t>(__x), __NV_E2M3);
    const __half2_raw hi = __nv_cvt_fp6x2_to_halfraw2(static_cast<__nv_fp6x2_storage_t>(__x >> 16), __NV_E2M3);
    return float4{__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                  __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y))};
  }
#endif
#endif
};

#endif
