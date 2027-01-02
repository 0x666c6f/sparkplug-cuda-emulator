// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/std/bit> C++20 cuda::std::bit_cast scalar float-to-word round trips.
#pragma once

#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace bit_cast_float_word_checks {

static_assert(__cplusplus >= 202002L, "requires C++20");

static_assert(cuda::std::bit_cast<uint32_t>(+0.0f) == 0x00000000u);
static_assert(cuda::std::bit_cast<uint32_t>(-0.0f) == 0x80000000u);
static_assert(cuda::std::bit_cast<uint32_t>(cuda::std::bit_cast<float>(0x7FC12345u)) == 0x7FC12345u);
static_assert(cuda::std::bit_cast<uint32_t>(cuda::std::bit_cast<float>(0xFFC12345u)) == 0xFFC12345u);
static_assert(cuda::std::bit_cast<uint64_t>(+0.0) == 0x0000000000000000ull);
static_assert(cuda::std::bit_cast<uint64_t>(-0.0) == 0x8000000000000000ull);
static_assert(cuda::std::bit_cast<uint64_t>(cuda::std::bit_cast<double>(0x7FF8000000123456ull)) ==
              0x7FF8000000123456ull);
static_assert(cuda::std::bit_cast<uint64_t>(cuda::std::bit_cast<double>(0xFFF8000000123456ull)) ==
              0xFFF8000000123456ull);
static_assert(noexcept(cuda::std::bit_cast<uint32_t>(0.0f)));
static_assert(noexcept(cuda::std::bit_cast<uint64_t>(0.0)));
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_cast<uint32_t>(0.0f)), uint32_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_cast<float>(0u)), float>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_cast<uint64_t>(0.0)), uint64_t>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::bit_cast<double>(0ull)), double>);

#ifdef CUDA_EMU_BCFW_FAULT_WRONG_SIZE_F32_TO_U64
inline uint64_t bad_f32_to_u64(float x) { return cuda::std::bit_cast<uint64_t>(x); }
#endif

#ifdef CUDA_EMU_BCFW_FAULT_WRONG_SIZE_F64_TO_U32
inline uint32_t bad_f64_to_u32(double x) { return cuda::std::bit_cast<uint32_t>(x); }
#endif

#ifdef CUDA_EMU_BCFW_FAULT_NON_TRIVIALLY_COPYABLE
struct NonTrivial {
  uint32_t v;
  NonTrivial(const NonTrivial& o) : v(o.v) {}
};
inline uint32_t bad_non_trivial(const NonTrivial& x) { return cuda::std::bit_cast<uint32_t>(x); }
#endif

#ifdef __CUDACC__
#define BC_HD __host__ __device__
#else
#define BC_HD
#endif

BC_HD inline uint32_t roundtrip_f32_u32(uint32_t bits) noexcept {
  volatile float f = cuda::std::bit_cast<float>(bits);
  float fval = f;
  uint32_t w = cuda::std::bit_cast<uint32_t>(fval);
  volatile float f2 = cuda::std::bit_cast<float>(w);
  return cuda::std::bit_cast<uint32_t>(static_cast<float>(f2));
}

BC_HD inline uint32_t roundtrip_f32_i32(uint32_t bits) noexcept {
  volatile float f = cuda::std::bit_cast<float>(bits);
  int32_t sw = cuda::std::bit_cast<int32_t>(static_cast<float>(f));
  volatile float f2 = cuda::std::bit_cast<float>(sw);
  return cuda::std::bit_cast<uint32_t>(static_cast<float>(f2));
}

BC_HD inline uint64_t roundtrip_f64_u64(uint64_t bits) noexcept {
  volatile double d = cuda::std::bit_cast<double>(bits);
  double dval = d;
  uint64_t w = cuda::std::bit_cast<uint64_t>(dval);
  volatile double d2 = cuda::std::bit_cast<double>(w);
  return cuda::std::bit_cast<uint64_t>(static_cast<double>(d2));
}

BC_HD inline uint64_t roundtrip_f64_i64(uint64_t bits) noexcept {
  volatile double d = cuda::std::bit_cast<double>(bits);
  int64_t sw = cuda::std::bit_cast<int64_t>(static_cast<double>(d));
  volatile double d2 = cuda::std::bit_cast<double>(sw);
  return cuda::std::bit_cast<uint64_t>(static_cast<double>(d2));
}

BC_HD inline uint64_t eval_case(int idx) noexcept {
  switch (idx) {
    // Group 0: float32_signed_zero_and_nan_roundtrip (0..7)
    case 0: {
#ifdef CUDA_EMU_BCFW_FAULT_CANONICALIZE_SPECIALS
      volatile float z = -0.0f;
      return cuda::std::bit_cast<uint32_t>(static_cast<float>(z) + 0.0f);
#else
      volatile float z = -0.0f;
      uint32_t w = cuda::std::bit_cast<uint32_t>(static_cast<float>(z));
      return roundtrip_f32_u32(w);
#endif
    }
    case 1: {
      volatile float z = +0.0f;
      uint32_t w = cuda::std::bit_cast<uint32_t>(static_cast<float>(z));
      return roundtrip_f32_u32(w);
    }
    case 2: return roundtrip_f32_u32(0x7FC00001u);
    case 3: return roundtrip_f32_u32(0xFFC00001u);
    case 4: return roundtrip_f32_u32(0x7FD55555u);
    case 5: return roundtrip_f32_u32(0xFFFFFFFFu);
    case 6: return roundtrip_f32_u32(0x7F800001u);
    case 7: return roundtrip_f32_u32(0xFFBF1234u);

    // Group 1: float32_subnormal_inf_and_signed_word (8..15)
    case 8:  return roundtrip_f32_u32(0x00000001u);
    case 9:  return roundtrip_f32_u32(0x80000001u);
    case 10: return roundtrip_f32_u32(0x007FFFFFu);
    case 11: return roundtrip_f32_u32(0x807FFFFFu);
    case 12: return roundtrip_f32_u32(0x7F800000u);
    case 13: return roundtrip_f32_u32(0xFF800000u);
    case 14: return roundtrip_f32_i32(0x80000000u);
    case 15: return roundtrip_f32_i32(0xFFC0BEEFu);

    // Group 2: float64_signed_zero_and_nan_roundtrip (16..23)
    case 16: {
      volatile double z = +0.0;
      uint64_t w = cuda::std::bit_cast<uint64_t>(static_cast<double>(z));
      return roundtrip_f64_u64(w);
    }
    case 17: {
      volatile double z = -0.0;
      uint64_t w = cuda::std::bit_cast<uint64_t>(static_cast<double>(z));
      return roundtrip_f64_u64(w);
    }
    case 18: return roundtrip_f64_u64(0x7FF8000000000001ull);
    case 19: return roundtrip_f64_u64(0xFFF8000000123456ull);
    case 20: return roundtrip_f64_u64(0x7FFAAAAAAAAAAAABull);
    case 21: return roundtrip_f64_u64(0xFFFFFFFFFFFFFFFFull);
    case 22: return roundtrip_f64_u64(0x7FF0000000000001ull);
    case 23: return roundtrip_f64_u64(0xFFF00000DEADBEEFull);

    // Group 3: float64_subnormal_inf_and_signed_word (24..31)
    case 24: return roundtrip_f64_u64(0x0000000000000001ull);
    case 25: return roundtrip_f64_u64(0x8000000000000001ull);
    case 26: return roundtrip_f64_u64(0x000FFFFFFFFFFFFFull);
    case 27: return roundtrip_f64_u64(0x800FFFFFFFFFFFFFull);
    case 28: return roundtrip_f64_u64(0x7FF0000000000000ull);
    case 29: return roundtrip_f64_u64(0xFFF0000000000000ull);
    case 30: return roundtrip_f64_i64(0x8000000000000000ull);
    case 31: return roundtrip_f64_i64(0xFFF8CAFEBABE0001ull);
  }
  return 0;
}

}  // namespace bit_cast_float_word_checks
