// SPDX-License-Identifier: Apache-2.0
// In place of the toolkit's cuda_bf16.h: BF16 functions for one number and for a pair. Outside API 1. The rules and what is absent are those of ../half.h.
#ifndef CUDA_EMU_CUDA_BF16_H
#define CUDA_EMU_CUDA_BF16_H

// CUDA announces the BF16 types to C++ code that tests for them.
#if defined(__cplusplus)
#define __CUDA_BF16_TYPES_EXIST__
#endif

#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
#include "../fp16_class.h"
CUDA_EMU_FP16_CLASSES(__nv_bfloat16, __nv_bfloat162, __half, __nv_bfloat162&&)
typedef __nv_bfloat16 nv_bfloat16;
typedef __nv_bfloat162 nv_bfloat162;
#else
struct __nv_bfloat16 {
  union {
    unsigned short __x;
    unsigned short code;
  };
};
struct alignas(4) __nv_bfloat162 {
  __nv_bfloat16 x, y;  // x is the low half of a register
};
#endif

#include "../half.h"
#define CUDA_EMU_HAS_BF16
#include "../cache_hints.h"

namespace emu {
namespace half_detail {

struct BF16 {
  typedef __nv_bfloat16 Value;
  typedef __nv_bfloat162 Pair;
  typedef uint16_t Bits;
  static constexpr int M = 7, E = 8;
  static constexpr Bits kNan = 0x7FFFu;
};
template <> struct Of<__nv_bfloat16> { typedef BF16 Format; };
inline float wide(__nv_bfloat16 a) { return bits<float>(uint32_t(a.code) << 16); }  // a NaN keeps its bits, a signaling one too: so does a GB10

}  // namespace half_detail
}  // namespace emu

#define CUDA_EMU_FN(R, name, args, e)                          \
  static inline R name args {                                  \
    using namespace emu::half_detail;                          \
    return e;                                                  \
  }

// Packing
CUDA_EMU_FN(__nv_bfloat162, make_bfloat162, (__nv_bfloat16 x, __nv_bfloat16 y), (__nv_bfloat162{x, y}))
CUDA_EMU_FN(__nv_bfloat162, __halves2bfloat162, (__nv_bfloat16 a, __nv_bfloat16 b), (__nv_bfloat162{a, b}))
CUDA_EMU_FN(__nv_bfloat162, __bfloat162bfloat162, (__nv_bfloat16 a), (__nv_bfloat162{a, a}))
CUDA_EMU_FN(__nv_bfloat16, __low2bfloat16, (__nv_bfloat162 a), a.x)
CUDA_EMU_FN(__nv_bfloat16, __high2bfloat16, (__nv_bfloat162 a), a.y)
CUDA_EMU_FN(__nv_bfloat162, __low2bfloat162, (__nv_bfloat162 a), (__nv_bfloat162{a.x, a.x}))
CUDA_EMU_FN(__nv_bfloat162, __high2bfloat162, (__nv_bfloat162 a), (__nv_bfloat162{a.y, a.y}))
CUDA_EMU_FN(__nv_bfloat162, __lows2bfloat162, (__nv_bfloat162 a, __nv_bfloat162 b), (__nv_bfloat162{a.x, b.x}))
CUDA_EMU_FN(__nv_bfloat162, __highs2bfloat162, (__nv_bfloat162 a, __nv_bfloat162 b), (__nv_bfloat162{a.y, b.y}))
CUDA_EMU_FN(short, __bfloat16_as_short, (__nv_bfloat16 a), short(a.code))
CUDA_EMU_FN(unsigned short, __bfloat16_as_ushort, (__nv_bfloat16 a), a.code)
CUDA_EMU_FN(__nv_bfloat16, __short_as_bfloat16, (short i), emu::of_word<__nv_bfloat16>(uint16_t(i)))
CUDA_EMU_FN(__nv_bfloat16, __ushort_as_bfloat16, (unsigned short i), emu::of_word<__nv_bfloat16>(i))

// Conversions
CUDA_EMU_FN(__nv_bfloat16, __float2bfloat16_rn, (float v), (narrow<BF16, emu::rounding::F32, rn>(v)))
CUDA_EMU_FN(__nv_bfloat16, __float2bfloat16_rz, (float v), (narrow<BF16, emu::rounding::F32, rz>(v)))
CUDA_EMU_FN(__nv_bfloat16, __float2bfloat16_ru, (float v), (narrow<BF16, emu::rounding::F32, ru>(v)))
CUDA_EMU_FN(__nv_bfloat16, __float2bfloat16_rd, (float v), (narrow<BF16, emu::rounding::F32, rd>(v)))
CUDA_EMU_FN(__nv_bfloat16, __float2bfloat16, (float v), __float2bfloat16_rn(v))
CUDA_EMU_FN(__nv_bfloat16, __double2bfloat16, (double v), (narrow<BF16, emu::rounding::F64, rn>(v)))
CUDA_EMU_FN(__nv_bfloat162, __float2bfloat162_rn, (float v), __bfloat162bfloat162(__float2bfloat16_rn(v)))
CUDA_EMU_FN(__nv_bfloat162, __floats2bfloat162_rn, (float x, float y), (__nv_bfloat162{__float2bfloat16_rn(x), __float2bfloat16_rn(y)}))
CUDA_EMU_FN(__nv_bfloat162, __float22bfloat162_rn, (float2 v), __floats2bfloat162_rn(v.x, v.y))
CUDA_EMU_FN(float, __bfloat162float, (__nv_bfloat16 a), wide(a))
CUDA_EMU_FN(float2, __bfloat1622float2, (__nv_bfloat162 a), make_float2(wide(a.x), wide(a.y)))
CUDA_EMU_FN(signed char, __bfloat162char_rz, (__nv_bfloat16 a), (emu::rounding::integer<BF16, signed char, rz>(a)))
CUDA_EMU_FN(unsigned char, __bfloat162uchar_rz, (__nv_bfloat16 a), (emu::rounding::integer<BF16, unsigned char, rz>(a)))
#define CUDA_EMU_INTEGER(name, T, m)                                                                            \
  CUDA_EMU_FN(T, __bfloat162##name##_##m, (__nv_bfloat16 a), (emu::rounding::integer<BF16, T, m>(a)))           \
  CUDA_EMU_FN(__nv_bfloat16, __##name##2bfloat16_##m, (T i), (emu::rounding::from<BF16, T, m>(i)))
#define CUDA_EMU_INTEGERS(m)                                                                                    \
  CUDA_EMU_INTEGER(int, int, m) CUDA_EMU_INTEGER(uint, unsigned int, m)                                         \
  CUDA_EMU_INTEGER(short, short, m) CUDA_EMU_INTEGER(ushort, unsigned short, m)                                 \
  CUDA_EMU_INTEGER(ll, long long, m) CUDA_EMU_INTEGER(ull, unsigned long long, m)
CUDA_EMU_INTEGERS(rn)
CUDA_EMU_INTEGERS(rz)
CUDA_EMU_INTEGERS(ru)
CUDA_EMU_INTEGERS(rd)
#undef CUDA_EMU_INTEGERS
#undef CUDA_EMU_INTEGER

#define CUDA_EMU_T __nv_bfloat16
#define CUDA_EMU_T2 __nv_bfloat162
#define CUDA_EMU_F emu::half_detail::BF16
#include "../fp16_family.h"
#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
CUDA_EMU_FP16_MEMBERS(__nv_bfloat16, bfloat16)
// From one type to the other with one rounding, by an instruction of its own.
inline __half::__half(__nv_bfloat16 v) : code(emu::half_detail::narrow<emu::half_detail::F16, emu::half_detail::BF16, emu::rounding::rn>(v).code) {}
inline __nv_bfloat16::__nv_bfloat16(__half v) : code(emu::half_detail::narrow<emu::half_detail::BF16, emu::half_detail::F16, emu::rounding::rn>(v).code) {}
#endif

#undef CUDA_EMU_FN

#ifdef CUDA_EMU_ATOMICS
static inline __nv_bfloat16 atomicAdd(__nv_bfloat16* const address, const __nv_bfloat16 val) {
  return emu::atomics::each<emu::atomics::DEVICE, __nv_bfloat16>("atomicAdd", address, val, [](__nv_bfloat16 a, __nv_bfloat16 b) { return __hadd(a, b); });
}
static inline __nv_bfloat162 atomicAdd(__nv_bfloat162* const address, const __nv_bfloat162 val) {
  return emu::atomics::each<emu::atomics::DEVICE, __nv_bfloat16>("atomicAdd", address, val, [](__nv_bfloat16 a, __nv_bfloat16 b) { return __hadd(a, b); });
}
#endif

#endif
