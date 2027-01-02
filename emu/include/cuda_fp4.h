// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_CUDA_FP4_H
#define CUDA_EMU_CUDA_FP4_H

#include "cuda_fp6.h"
#include "cuda_bf16.h"

// CUDA announces the FP4 types to C++ code that tests for them.
#if defined(__cplusplus)
#define __CUDA_FP4_TYPES_EXIST__
#endif

using __nv_fp4_storage_t = uint8_t;
using __nv_fp4x2_storage_t = uint8_t;
using __nv_fp4x4_storage_t = uint16_t;
enum __nv_fp4_interpretation_t { __NV_E2M1 };

namespace emu::small_float {
inline Format format(__nv_fp4_interpretation_t) { return {2, 1}; }
}  // namespace emu::small_float

static inline __nv_fp4_storage_t __nv_cvt_double_to_fp4(double x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<11, 52>(
      emu::bits<uint64_t>(x), emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp4x2_storage_t __nv_cvt_double2_to_fp4x2(double2 x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_double_to_fp4(x.x, kind, mode);
  return lo | (__nv_cvt_double_to_fp4(x.y, kind, mode) << 4);
}

static inline __nv_fp4_storage_t __nv_cvt_float_to_fp4(float x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 23>(
      emu::bits<uint32_t>(x), emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(float2 x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_float_to_fp4(x.x, kind, mode);
  return lo | (__nv_cvt_float_to_fp4(x.y, kind, mode) << 4);
}

static inline __nv_fp4_storage_t __nv_cvt_halfraw_to_fp4(__half_raw x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<5, 10>(
      x.x, emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp4x2_storage_t __nv_cvt_halfraw2_to_fp4x2(__half2_raw x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_halfraw_to_fp4(__half_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_halfraw_to_fp4(__half_raw{x.y}, kind, mode) << 4);
}

static inline __nv_fp4_storage_t __nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 7>(
      x.x, emu::small_float::format(kind), emu::small_float::fp4_fp6_rounding(mode));
}
static inline __nv_fp4x2_storage_t __nv_cvt_bfloat16raw2_to_fp4x2(__nv_bfloat162_raw x, __nv_fp4_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw{x.y}, kind, mode) << 4);
}

static inline __half_raw __nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t x, __nv_fp4_interpretation_t kind) {
  return {emu::small_float::expand<10>(x, emu::small_float::format(kind))};
}
static inline __half2_raw __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t x, __nv_fp4_interpretation_t kind) {
  return {__nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x), kind).x, __nv_cvt_fp4_to_halfraw(__nv_fp4_storage_t(x >> 4), kind).x};
}

static inline __nv_bfloat16_raw __nv_cvt_fp4_to_bf16raw(__nv_fp4_storage_t x, __nv_fp4_interpretation_t kind) {
  return {emu::small_float::expand<7>(x, emu::small_float::format(kind))};
}
static inline __nv_bfloat162_raw __nv_cvt_fp4x2_to_bf162raw(__nv_fp4x2_storage_t x, __nv_fp4_interpretation_t kind) {
  return {__nv_cvt_fp4_to_bf16raw(__nv_fp4_storage_t(x), kind).x, __nv_cvt_fp4_to_bf16raw(__nv_fp4_storage_t(x >> 4), kind).x};
}

// One E2M1 value occupies the low nibble. A default-initialized object
// leaves its storage untouched, while value initialization zeroes the byte.
struct __nv_fp4_e2m1 {
  __nv_fp4_storage_t __x;
  __nv_fp4_e2m1() = default;

#ifndef __CUDA_NO_FP4_CONVERSIONS__
  explicit __nv_fp4_e2m1(__half x)
      : __x(__nv_cvt_halfraw_to_fp4({__half_as_ushort(x)}, __NV_E2M1, cudaRoundNearest)) {}
  explicit __nv_fp4_e2m1(__nv_bfloat16 x)
      : __x(__nv_cvt_bfloat16raw_to_fp4({__bfloat16_as_ushort(x)}, __NV_E2M1, cudaRoundNearest)) {}
  explicit __nv_fp4_e2m1(float x) : __x(__nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest)) {}
  explicit __nv_fp4_e2m1(double x) : __x(__nv_cvt_double_to_fp4(x, __NV_E2M1, cudaRoundNearest)) {}

  explicit __nv_fp4_e2m1(short x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(int x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(long x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(long long x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(unsigned short x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(unsigned x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(unsigned long x) : __nv_fp4_e2m1(float(x)) {}
  explicit __nv_fp4_e2m1(unsigned long long x) : __nv_fp4_e2m1(float(x)) {}

#ifndef __CUDA_NO_FP4_CONVERSION_OPERATORS__
  explicit operator __half() const { return __ushort_as_half(__nv_cvt_fp4_to_halfraw(__x, __NV_E2M1).x); }
  explicit operator __nv_bfloat16() const {
    return __ushort_as_bfloat16(__nv_cvt_fp4_to_bf16raw(__x, __NV_E2M1).x);
  }
  explicit operator float() const { return __half2float(static_cast<__half>(*this)); }
  explicit operator double() const { return static_cast<float>(*this); }
  explicit operator bool() const { return (__x & 7) != 0; }

  // Every finite E2M1 magnitude is at most six. Truncate once toward
  // zero and clamp negative results before converting to unsigned.
  explicit operator int() const { return static_cast<int>(static_cast<float>(*this)); }
  explicit operator unsigned() const { return (__x & 8) ? 0u : static_cast<unsigned>(static_cast<int>(*this)); }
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

// Two E2M1 values packed into one byte: low nibble is lane x, high nibble is
// lane y. A default-initialized object leaves its storage untouched, while
// value initialization zeroes the byte.
struct __nv_fp4x2_e2m1 {
  __nv_fp4x2_storage_t __x;
  __nv_fp4x2_e2m1() = default;

#ifndef __CUDA_NO_FP4_CONVERSIONS__
  explicit __nv_fp4x2_e2m1(__half2 x)
      : __x(__nv_cvt_halfraw2_to_fp4x2({__half_as_ushort(x.x), __half_as_ushort(x.y)}, __NV_E2M1, cudaRoundNearest)) {}
  explicit __nv_fp4x2_e2m1(__nv_bfloat162 x)
      : __x(__nv_cvt_bfloat16raw2_to_fp4x2({__bfloat16_as_ushort(x.x), __bfloat16_as_ushort(x.y)}, __NV_E2M1,
                                           cudaRoundNearest)) {}
  explicit __nv_fp4x2_e2m1(float2 x) : __x(__nv_cvt_float2_to_fp4x2(x, __NV_E2M1, cudaRoundNearest)) {}
  explicit __nv_fp4x2_e2m1(double2 x) : __x(__nv_cvt_double2_to_fp4x2(x, __NV_E2M1, cudaRoundNearest)) {}

#ifndef __CUDA_NO_FP4_CONVERSION_OPERATORS__
  explicit operator __half2() const {
    const __half2_raw r = __nv_cvt_fp4x2_to_halfraw2(__x, __NV_E2M1);
    return __half2{__ushort_as_half(r.x), __ushort_as_half(r.y)};
  }
  explicit operator __nv_bfloat162() const {
    const __nv_bfloat162_raw r = __nv_cvt_fp4x2_to_bf162raw(__x, __NV_E2M1);
    return __nv_bfloat162{__ushort_as_bfloat16(r.x), __ushort_as_bfloat16(r.y)};
  }
  explicit operator float2() const {
    const __half2 h = static_cast<__half2>(*this);
    return float2{__half2float(h.x), __half2float(h.y)};
  }
#endif
#endif
};

// Four E2M1 values packed into two bytes: nibbles 0..3 hold lanes x, y, z, w.
// A default-initialized object leaves its storage untouched, while value
// initialization zeroes both bytes.
struct alignas(2) __nv_fp4x4_e2m1 {
  __nv_fp4x4_storage_t __x;
  __nv_fp4x4_e2m1() = default;

#ifndef __CUDA_NO_FP4_CONVERSIONS__
  explicit __nv_fp4x4_e2m1(__half2 flo, __half2 fhi)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_halfraw2_to_fp4x2({__half_as_ushort(flo.x), __half_as_ushort(flo.y)}, __NV_E2M1,
                                       cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_halfraw2_to_fp4x2({__half_as_ushort(fhi.x), __half_as_ushort(fhi.y)},
                                                              __NV_E2M1, cudaRoundNearest))
             << 8))) {}
  explicit __nv_fp4x4_e2m1(__nv_bfloat162 flo, __nv_bfloat162 fhi)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_bfloat16raw2_to_fp4x2({__bfloat16_as_ushort(flo.x), __bfloat16_as_ushort(flo.y)}, __NV_E2M1,
                                           cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_bfloat16raw2_to_fp4x2(
                 {__bfloat16_as_ushort(fhi.x), __bfloat16_as_ushort(fhi.y)}, __NV_E2M1, cudaRoundNearest))
             << 8))) {}
  explicit __nv_fp4x4_e2m1(float4 f)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_float2_to_fp4x2(float2{f.x, f.y}, __NV_E2M1, cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_float2_to_fp4x2(float2{f.z, f.w}, __NV_E2M1, cudaRoundNearest)) << 8))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  explicit __nv_fp4x4_e2m1(double4 f)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_double2_to_fp4x2(double2{f.x, f.y}, __NV_E2M1, cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_double2_to_fp4x2(double2{f.z, f.w}, __NV_E2M1, cudaRoundNearest)) << 8))) {}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
  explicit __nv_fp4x4_e2m1(double4_16a f)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_double2_to_fp4x2(double2{f.x, f.y}, __NV_E2M1, cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_double2_to_fp4x2(double2{f.z, f.w}, __NV_E2M1, cudaRoundNearest)) << 8))) {}
  explicit __nv_fp4x4_e2m1(double4_32a f)
      : __x(static_cast<__nv_fp4x4_storage_t>(
            __nv_cvt_double2_to_fp4x2(double2{f.x, f.y}, __NV_E2M1, cudaRoundNearest) |
            (static_cast<unsigned>(__nv_cvt_double2_to_fp4x2(double2{f.z, f.w}, __NV_E2M1, cudaRoundNearest)) << 8))) {}

#ifndef __CUDA_NO_FP4_CONVERSION_OPERATORS__
  explicit operator float4() const {
    const __half2_raw lo = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(__x), __NV_E2M1);
    const __half2_raw hi = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(__x >> 8), __NV_E2M1);
    return float4{__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
                  __half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y))};
  }
#endif
#endif
};

#endif
