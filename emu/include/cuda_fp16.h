/* cuda_fp16.h — in place of the toolkit's, which a machine without CUDA does not have: the part of it that the emulator supports. */
#ifndef CUDA_EMU_CUDA_FP16_H
#define CUDA_EMU_CUDA_FP16_H

#include "../arith.h"

// CUDA announces the FP16 types to C++ code that tests for them.
#if defined(__cplusplus)
#define __CUDA_FP16_TYPES_EXIST__
#endif

#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
#include "../fp16_class.h"
CUDA_EMU_FP16_CLASSES(__half, __half2, __nv_bfloat16, const __half2&&)
typedef __half half, nv_half, __nv_half;
typedef __half2 half2, nv_half2, __nv_half2;
typedef __half_raw __nv_half_raw;
typedef __half2_raw __nv_half2_raw;
#else
#include "../fp16_raw.h"
// CUDA's names: the struct is __half and half is another name for it, as CCCL declares (struct __half;).
struct __half {
  union {
    uint16_t __x;
    uint16_t code;
  };
  constexpr operator __half_raw() const { return __half_raw{__x}; }  // the word, both ways, as with CUDA's class: CCCL's limits use them
};
constexpr __half_raw::operator __half() const { return __half{{x}}; }  // so __half stays a plain struct: half{word} is that word
typedef __half half;
#endif
#define CUDA_EMU_HAS_HALF
#include "../cache_hints.h"
namespace emu {
// The number with this word. T{word} is that only where T is a plain struct: the class makes a number of that value.
template <class T> inline T of_word(uint16_t word) {
  T v;
  v.code = word;
  return v;
}
}  // namespace emu
static inline half __ushort_as_half(uint16_t code) { return emu::of_word<half>(code); }
static inline uint16_t __half_as_ushort(half h) { return h.code; }
static inline half __float2half_rn(float v) { return emu::of_word<half>(emu::half_rn(v)); }
static inline float __half2float(half h) { return emu::float_of_half(h.code); }

#if defined(CUDA_EMU_ENABLE_HALF_CLASSES) || defined(CUDA_EMU_NVCC)  // the classes, or the other functions of CUDA's header
#include "../half.h"
#endif

#endif
