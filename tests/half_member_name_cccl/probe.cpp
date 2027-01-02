// SPDX-License-Identifier: Apache-2.0
// Unchanged libcu++ code of CCCL 13.5 on __half and __nv_bfloat16: cuda/std/__floating_point/storage.h reaches their word
// through a class derived from them that says `using _Tp::__x;`. The classification functions and copysign read the word
// that way (__fp_get_storage), numeric_limits makes its values that way (__fp_from_storage). Each line printed is one word
// and what libcu++ says of it; check.py compares the lines with IEEE 754 binary16 and bfloat16, computed in Python.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <type_traits>

#if !_CCCL_HAS_NVFP16() || !_CCCL_HAS_NVBF16()
#error "libcu++ does not see __half and __nv_bfloat16, so the storage path under test is not compiled"
#endif

// Only the layout that libcu++ relies on: two bytes, aligned as two, the word first. What the word holds is checked by value.
template <class T>
struct layout {
  static_assert(sizeof(T) == 2, "CCCL storage layout: the type is not two bytes");
  static_assert(alignof(T) == 2, "CCCL storage layout: the type is not aligned as two bytes");
  static_assert(std::is_standard_layout_v<T>, "CCCL storage layout: the type is not standard layout");
  static_assert(std::is_trivially_copyable_v<T>, "CCCL storage layout: the type is not trivially copyable");
  static_assert(offsetof(T, __x) == 0, "CCCL storage layout: __x is not the first two bytes");
};
template struct layout<__half>;
template struct layout<__nv_bfloat16>;

namespace {

const char* fp_class(int c) {
  switch (c) {
    case FP_ZERO: return "zero";
    case FP_SUBNORMAL: return "subnormal";
    case FP_NORMAL: return "normal";
    case FP_INFINITE: return "infinite";
    case FP_NAN: return "nan";
  }
  return "unknown";
}

template <class T>
unsigned word(T v) {
  return static_cast<unsigned>(cuda::std::__fp_get_storage(v));
}

template <class T>
void rows(const char* name, const unsigned short (&words)[18]) {
  const T plus_zero = cuda::std::__fp_from_storage<T>(uint16_t(0x0000u));
  const T minus_zero = cuda::std::__fp_from_storage<T>(uint16_t(0x8000u));
  for (unsigned short w : words) {
    const T v = cuda::std::__fp_from_storage<T>(uint16_t(w));
    std::printf("%s %04x storage=%04x signbit=%d isnan=%d isinf=%d isfinite=%d isnormal=%d class=%s copysign+=%04x copysign-=%04x\n",
                name, w, word(v), int(cuda::std::signbit(v)), int(cuda::std::isnan(v)), int(cuda::std::isinf(v)),
                int(cuda::std::isfinite(v)), int(cuda::std::isnormal(v)), fp_class(cuda::std::fpclassify(v)),
                word(cuda::std::copysign(v, plus_zero)), word(cuda::std::copysign(v, minus_zero)));
  }
  using L = cuda::std::numeric_limits<T>;
  std::printf("%s limits infinity=%04x quiet_NaN=%04x signaling_NaN=%04x min=%04x denorm_min=%04x max=%04x lowest=%04x "
              "epsilon=%04x round_error=%04x\n",
              name, word(L::infinity()), word(L::quiet_NaN()), word(L::signaling_NaN()), word(L::min()), word(L::denorm_min()),
              word(L::max()), word(L::lowest()), word(L::epsilon()), word(L::round_error()));
}

// Zeros, the smallest and largest subnormals, the smallest normal, one, the largest finite, infinities, quiet NaNs,
// signaling NaNs with payloads and the all-ones NaNs, each with both signs where it has one.
constexpr unsigned short kHalf[18] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff,
                                      0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0x7d55, 0x7fff, 0xffff};
constexpr unsigned short kBf16[18] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f,
                                      0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0x7faa, 0x7fff, 0xffff};

}  // namespace

int main() {
  rows<__half>("half", kHalf);
  rows<__nv_bfloat16>("bf16", kBf16);
  return 0;
}
