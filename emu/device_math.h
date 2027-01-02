// SPDX-License-Identifier: Apache-2.0
// CUDA's <math.h> functions of FP32 numbers with the bits of a GB10: sinf, expf, powf, erff, tgammaf and the others listed at the end, and the overloads
// sin(float), std::sin(float) and so on. A file has them when it includes this header, after those of the C++ library. half.h and cuda_bf16.h have to stand on
// the same side of it. Outside API 1.
//
// nvcc compiles each into a sequence of operations that round once, some with a start from the approximate unit (approx_unit.h). Here is the same sequence, that of
// CUDA 13.5 where 13.0 has another (expm1f, erff and the Bessel functions) unless CUDA_EMU_MATH_TOOLKIT is 13000 (see below), so
// a host's C library, which is often nearer to the exact answer, has no part in the values. Subnormals stay, as nvcc has it by default. Define CUDA_EMU_FTZ
// before the include for `nvcc -ftz=true`. -use_fast_math makes other sequences of sinf and its like: see fast_math.h for those.
//
// The names become macros, since the library declares functions of the same names and the host compiler knows their values. An overload for double goes to
// the C library as before, but for logb, ilogb, log1p, acosh, asinh, cbrt, rcbrt, sinpi, erfinv, erfc, erfcx, erfcinv, normcdfinv, tgamma, cospi, sincospi, exp10, rsqrt, normcdf, rhypot, norm3d, rnorm3d, norm4d and rnorm4d, which have the GB10's FP64 sequence (struct Fp64); where it has
// none, as for cyl_bessel_i0(double), the call does not compile. abs(float) alone is no macro.
#ifndef CUDA_EMULATOR_DEVICE_MATH_H
#define CUDA_EMULATOR_DEVICE_MATH_H

#include <math.h>
#include <stdlib.h>
#include <type_traits>

#include "approx_unit.h"
#include "arith.h"
#include "fast_math.h"
#include "fdiv_rn.h"
#include "rounding.h"

// CUDA_EMU_MATH_TOOLKIT is the CUDART_VERSION whose sequences the names below give where CUDA 13.0 and 13.5 differ: 13050, the CUDART_VERSION of the
// emulator, unless the build sets 13000. Each such function also takes it as its template argument, as expm1<13000>(x).
#ifndef CUDA_EMU_MATH_TOOLKIT
#define CUDA_EMU_MATH_TOOLKIT 13050
#endif
static_assert(CUDA_EMU_MATH_TOOLKIT == 13000 || CUDA_EMU_MATH_TOOLKIT == 13050, "CUDA_EMU_MATH_TOOLKIT is 13000 or 13050");

namespace emu {
namespace device_math {

constexpr float kInf = __builtin_inff();

// The operations of PTX that the functions below use. FTZ: subnormal operands and results are zeros, as with nvcc -ftz=true.
template <bool FTZ> struct Operations {
  static float word(uint32_t w) { return bits<float>(w); }
  static uint32_t code(float v) { return bits<uint32_t>(v); }
  static float in(float v) { return FTZ && (code(v) & 0x7FFFFFFFu) < 0x00800000u ? word(code(v) & 0x80000000u) : v; }
  static double wide(float v) { return double(FTZ && v != v ? word(0x7FFFFFFFu) : in(v)); }
  static float add(float a, float b) { return in(add_rn(in(a), in(b))); }
  static float sub(float a, float b) { return in(add_rn(in(a), -in(b))); }
  static float mul(float a, float b) { return fast_math::mul<FTZ>(a, b); }
  static float fma(float a, float b, float c) {
    if (!FTZ) return fma_rn(a, b, c);
    a = in(a), b = in(b), c = in(c);
    return fast_math::flush_result(fma_rn(a, b, c), [=] { return ::fabsf(a) < ::fabsf(b) ? fma_rn(a * 0x1p24f, b, c * 0x1p24f) : fma_rn(a, b * 0x1p24f, c * 0x1p24f); });
  }
  template <int N> static float poly(float x, const float (&c)[N]) {
    float v = c[0];
    for (int i = 1; i < N; ++i) v = fma(v, x, c[i]);
    return v;
  }
  static float abs(float v) { return result(word(code(in(v)) & 0x7FFFFFFFu)); }
  static float neg(float v) { return result(word(code(in(v)) ^ 0x80000000u)); }
  static float signed_as(float sign, float v) { return word((code(v) & 0x7FFFFFFFu) | (code(sign) & 0x80000000u)); }
  static bool eq(float a, float b) { return in(a) == in(b); }
  static bool lt(float a, float b) { return in(a) < in(b); }
  static bool le(float a, float b) { return in(a) <= in(b); }
  static bool gt(float a, float b) { return in(a) > in(b); }
  static bool ge(float a, float b) { return in(a) >= in(b); }

  // Toward zero: an exact FP64 value, or one with its lost part, whose last bits then go.
  static float cut(double v) {
    const float r = float(v);
    return ::fabs(double(r)) > ::fabs(v) ? word(code(r) - 1u) : r;
  }
  static float mul_rz(float a, float b) { const double p = double(in(a)) * double(in(b)); return in(p - p == 0.0 ? cut(p) : mul_rn(in(a), in(b))); }
  static float add_rz(float a, float b) {
    const double x = in(a), y = in(b), s = x + y;
    if (s - s != 0.0 || s == 0.0) return add_rn(in(a), in(b));
    const double t = s - x, lost = (x - (s - t)) + (y - t);
    return in(cut(lost != 0.0 && (lost < 0.0) == (s > 0.0) ? bits<double>(bits<uint64_t>(s) - 1u) : s));
  }
  static float fma_rz(float a, float b, float c) { return in(result(rounding::fma<rounding::F32, rounding::rz>(in(a), in(b), in(c)))); }
  static float div_rn(float a, float b) {
    a = in(a), b = in(b);
    const float v = emu::div_rn(a, b);
    return FTZ ? fast_math::flush_result(v, [=] { return emu::div_rn(a * 0x1p24f, b); }) : v;
  }
  // One NaN gives the other number, and of two zeros the positive one is the larger.
  static float max(float a, float b) { a = in(a), b = in(b); return a != a ? result(b) : b != b || a > b || (a == b && !(code(a) >> 31)) ? a : b; }
  static float min(float a, float b) { a = in(a), b = in(b); return a != a ? result(b) : b != b || a < b || (a == b && code(a) >> 31) ? a : b; }
  // 252 * v + (2^23 + 2^22 + 1) rounded down, for v held between 0 and 1. The sum's last place is 1.
  static float notches(float v) {
    v = in(v);
    return 0x1.800002p+23f + float(::floor(252.0 * double(v > 0.0f ? v < 1.0f ? v : 1.0f : 0.0f)));
  }
  static float whole_number(float v, double (*round)(double)) { return result(float(round(double(in(v))))); }
  static float nearest(float v) { return whole_number(v, ::rint); }
  static float whole(float v) { return whole_number(v, ::trunc); }
  static float down(float v) { return whole_number(v, ::floor); }
  static float up(float v) { return whole_number(v, ::ceil); }
  static uint32_t to_int(float v) { return v != v ? 0u : v >= 0x1p31f ? 0x7FFFFFFFu : v < -0x1p31f ? 0x80000000u : uint32_t(int32_t(v)); }
  static uint32_t to_uint(float v) { return v > 0.0f ? v < 0x1p32f ? uint32_t(v) : 0xFFFFFFFFu : 0u; }
  static uint32_t to_int_near(float v) { return uint32_t(int_rn(v)); }
  static float from_int(uint32_t v) { return float(int32_t(v)); }
  static uint32_t clz(uint32_t v) { return v ? uint32_t(__builtin_clz(v)) : 32u; }
  static float reduced(uint64_t v) { return float(double(int64_t(v)) * 0x1.921fb54442d19p-64); }
  static float sqrt(float v) { return result(::sqrtf(in(v))); }

  // The approximate unit alone, which takes subnormals as zeros, and the PTX instructions that scale them
  static float unit_rcp(float v) { return word(approx_unit::rcp(code(v))); }
  static float unit_rsqrt(float v) { return word(approx_unit::rsqrt(code(v))); }
  static float unit_ex2(float v) { return word(approx_unit::ex2(code(v))); }
  static float unit_lg2(float v) { return word(approx_unit::lg2(code(v))); }
  static float unit_div(float a, float b) { return Operations<true>::mul(a, unit_rcp(b)); }
  static bool small(float v) { return (code(v) & 0x7FFFFFFFu) < 0x00800000u; }
  static float rsqrt(float v) { return !FTZ && small(v) ? mul(unit_rsqrt(mul(v, 0x1p24f)), 0x1p12f) : unit_rsqrt(v); }
  static float div(float a, float b) { return !FTZ && small(b) ? mul(mul(a, 0x1p24f), unit_rcp(mul(b, 0x1p24f))) : mul(a, unit_rcp(b)); }
  static float ex2(float v) { return fast_math::ex2<FTZ>(v); }
  static float lg2(float v) { return fast_math::lg2<FTZ>(v); }
};

// What nvcc makes of <math.h>'s functions of one float. Each name is CUDA's without its last f.
// The operations round once and are not contracted: a fused one is written fma. poly(x, {a, b, c}) is (a * x + b) * x + c, fused.
template <bool FTZ> struct Device : Operations<FTZ> {
  typedef Operations<FTZ> O;
  using O::abs; using O::add; using O::add_rz; using O::clz; using O::code; using O::signed_as; using O::div; using O::div_rn; using O::down; using O::eq; using O::ex2; using O::fma; using O::fma_rz; using O::from_int; using O::ge; using O::gt;
  using O::le; using O::lg2; using O::lt; using O::max; using O::min; using O::mul; using O::mul_rz; using O::nearest; using O::neg; using O::notches; using O::poly; using O::rsqrt; using O::sub; using O::to_int; using O::to_uint; using O::unit_div;
  using O::unit_ex2; using O::unit_lg2; using O::unit_rcp; using O::unit_rsqrt; using O::up; using O::whole; using O::word;

  // Trigonometry: x less k quarter turns, |rest| up to pi / 4
  struct Quarter { float rest; uint32_t k; };
  static Quarter quarter(float x) {
    if (!ge(abs(x), 105615.0f)) {
      const uint32_t k = O::to_int_near(mul(x, 0x1.45f306p-1f));
      const float n = from_int(k);
      return {fma(n, -0x1.84698ap-48f, fma(n, -0x1.4442dp-24f, fma(n, -0x1.921fb4p+0f, x))), k};
    }
    if (eq(abs(x), kInf)) return {mul(x, 0.0f), 0};
    // 2 / pi in 192 bits times the mantissa, of which the 96 bits around the binary point are needed
    const uint32_t digits[] = {0x3C439041u, 0xDB629599u, 0xF534DDC0u, 0xFC2757D1u, 0x4E441529u, 0xA2F9836Eu}, w = code(x), m = w << 8 | 0x80000000u;
    uint32_t r[7]; uint64_t carry = 0;
    for (int i = 0; i < 6; ++i) carry += uint64_t(digits[i]) * m, r[i] = uint32_t(carry), carry >>= 32;
    r[6] = uint32_t(carry);
    const uint32_t shift = w >> 23 & 31u, at = 6u - (((w >> 23 & 0xE0u) - 128u) >> 5);
    uint32_t high = r[at], low = r[at - 1];
    if (shift) high = high << shift | low >> (32u - shift), low = low << shift | r[at - 2] >> (32u - shift);
    const uint32_t top = high << 2 | low >> 30, flip = 0u - (top >> 31), k = (top >> 31) + (high >> 30);
    const float rest = O::reduced(uint64_t(top ^ flip) << 32 | (low << 2 ^ flip));
    return {(top ^ w) >> 31 ? neg(rest) : rest, w >> 31 ? 0u - k : k};
  }
  static float wave(Quarter q, uint32_t k) {
    const float s = mul(q.rest, q.rest), first = k & 1u ? 1.0f : q.rest;
    const float p = k & 1u ? poly(s, {0x1.9758p-16f, -0x1.6c0fdap-10f, 0x1.555576p-5f, -0x1.fffffep-2f}) : poly(s, {-0x1.9a82a6p-13f, 0x1.110bc8p-7f, -0x1.55555p-3f});
    const float v = fma(p, fma(s, first, 0.0f), first);
    return k & 2u ? sub(0.0f, v) : v;
  }
  static float sin(float x) { const Quarter q = quarter(x); return wave(q, q.k); }
  static float cos(float x) { const Quarter q = quarter(x); return wave(q, q.k + 1u); }
  static float tan(float x) {
    const Quarter q = quarter(x);
    const float s = mul(q.rest, q.rest);
    const float p = poly(s, {0x1.32p-7f, 0x1.acp-9f, 0x1.8ep-6f, 0x1.b6p-5f, 0x1.11287p-3f, 0x1.55551p-2f});
    const float t = eq(abs(q.rest), 0x1.016878p-11f) ? q.rest : fma(p, mul(s, q.rest), q.rest);
    return q.k & 1u ? unit_rcp(neg(t)) : t;
  }
  // sin and cos of pi * rest, by the parity of k
  static float half_turns(float rest, uint32_t k) {
    const float s = mul(rest, rest);
    const float odd = poly(s, {0x1.d09c24p-3f, -0x1.55a5cp+0f, 0x1.03c19ep+2f, -0x1.3bd3ccp+2f, 1.0f});
    const float even = fma(rest, 0x1.921fb6p+1f, fma(poly(s, {-0x1.2f5992p-1f, 0x1.466b2p+1f, -0x1.4abbecp+2f}), fma(s, rest, 0.0f), 0.0f));
    const float v = k & 1u ? odd : even;
    return k & 2u ? sub(0.0f, v) : v;
  }
  static float sinpi(float x) {
    const float n = nearest(add(x, x));
    return eq(x, whole(x)) ? mul(x, 0.0f) : half_turns(fma(n, -0.5f, x), to_int(n));
  }
  static float cospi(float x) {
    if (gt(abs(x), 0x1p+24f)) x = mul(x, 0.0f);
    const float n = nearest(add(x, x));
    return half_turns(fma(n, -0.5f, x), to_int(n) + 1u);
  }

  // Exponentials
  struct Scaled { float value, scale; };  // e^x is their product
  static Scaled exp_parts(float x, float per_ln2_252, float log2e, float rest) {
    const float n = notches(poly(x, {per_ln2_252, 0.5f}));
    return {unit_ex2(fma(x, rest, fma(x, log2e, neg(add(n, -0x1.8000fep+23f))))), word(code(n) << 23)};
  }
  static float exp(float x) { const Scaled e = exp_parts(x, 0x1.77313ap-8f, 0x1.715476p+0f, 0x1.4ae0cp-26f); return mul(e.value, e.scale); }
  static float exp10(float x) { const Scaled e = exp_parts(x, 0x1.aff4c4p-7f, 0x1.a934fp+1f, 0x1.2f346ep-24f); return mul(e.value, e.scale); }
  static float exp2(float x) { return ex2(x); }
  // Toolkit is the CUDART_VERSION whose sequence it is, 13000 or 13050.
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float expm1(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    if (Toolkit == 13050) {
      const float t = gt(abs(x), 88.72284f) ? signed_as(x, 88.72284f) : x;
      const float n = fma(t, 0x1.715476p+0f, 0x1.8000fep+23f), k = add(n, -0x1.8000fep+23f);
      const float r = fma(k, -0x1.efa39ep-25f, fma(k, -0x1.62e42ep-1f, t));
      const bool big = ge(k, 25.0f);
      const float scale = eq(k, -128.0f) ? 0.0f : word((code(n) << 23) - (big ? 0x00800000u : 0u));
      const float p = fma(poly(r, {0x1.6b658cp-10f, 0x1.1226acp-7f, 0x1.55535ep-5f, 0x1.5554b2p-3f, 0x1.000006p-1f, 0.0f}), r, r);
      const float v = fma(p, scale, neg(sub(1.0f, scale)));
      return big ? add(v, v) : v;
    }
    const float n = lt(abs(x), 0x1.a3d70ap-2f) ? 0.0f : nearest(mul(x, 0x1.715476p+0f));
    const float r = fma(n, -0x1.7f7d1cp-20f, fma(n, -0x1.62e4p-1f, x));
    const bool end = eq(n, 128.0f);
    const float k = end ? 127.0f : n, scale = ex2(k);
    const float p = mul(r, poly(r, {0x1.6bd7ccp-10f, 0x1.12acc6p-7f, 0x1.5557c6p-5f, 0x1.5553ecp-3f, 0x1.fffffcp-2f}));
    const float v = fma(fma(p, r, r), scale, add(scale, -1.0f));
    if (eq(x, 0.0f)) return add(x, x);
    return lt(k, -25.0f) ? -1.0f : gt(k, 128.0f) ? kInf : end ? add(v, v) : v;
  }
  // The same under the name that the macro expm1 makes of it, so that Device<false>::expm1<13050>(x) works behind the header.
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cuda_emu_expm1(float x) { return expm1<Toolkit>(x); }
  // e^x / 4 for sinh and cosh, e^x for erfc
  static float exp_near(float x, float bias) {
    float n = whole(mul(x, 0x1.715476p+0f));
    if (gt(abs(n), 126.0f)) n = signed_as(n, 126.0f);
    const float r = mul(fma(n, 0x1.05c61p-29f, fma(n, -0x1.62e43p-1f, x)), 0x1.715476p+0f);
    return mul(unit_ex2(r), word(code(add(n, bias)) << 23));
  }
  static float sinh(float x) {
    const float a = abs(x), s = mul(x, x);
    if (ge(a, 1.0f)) { const float e = exp_near(a, 0x1.8000fap+23f); return signed_as(x, fma(e, 2.0f, unit_div(-0.125f, e))); }
    return fma(mul(s, poly(s, {0x1.7a15b4p-19f, 0x1.9ffe92p-13f, 0x1.111134p-7f, 0x1.555556p-3f})), x, x);
  }
  static float cosh(float x) { const float e = exp_near(abs(x), 0x1.8000fap+23f); return fma(e, 2.0f, unit_div(0.125f, e)); }
  static float tanh(float x) {
    const float a = abs(x), s = mul(x, x);
    if (ge(a, 0x1.333334p-1f)) return signed_as(x, ge(a, 0x1.205968p+3f) ? 1.0f : poly(unit_rcp(add(unit_ex2(mul(a, 0x1.715476p+1f)), 1.0f)), {-2.0f, 1.0f}));
    return fma(poly(s, {0x1.01e104p-6f, -0x1.ac795cp-5f, 0x1.10b282p-3f, -0x1.5553dap-2f, 0.0f}), x, x);
  }

  // Logarithms: x = m * 2^e with m near 1. The word of 2^-e's exponent comes from a subtraction, which carries for m below the middle.
  struct Parts { float x, m, e; };
  static Parts parts(float x, uint32_t middle) {
    const bool low = lt(x, 0x1p-126f);
    if (low) x = mul(x, 0x1p23f);
    const uint32_t w = code(x), e = (w - middle) & 0xFF800000u;
    return {x, add(word(w - e), -1.0f), fma(from_int(e), 0x1p-23f, low ? -23.0f : 0.0f)};
  }
  static float log_end(float x, float v) { return eq(x, 0.0f) ? -kInf : code(x) > 0x7F7FFFFFu ? fma(x, kInf, kInf) : v; }
  static float log(float x) {
    const Parts p = parts(x, 0x3F2AAAABu);
    const float t = mul(p.m, poly(p.m, {-0x1.0aa04ep-3f, 0x1.2073ecp-3f, -0x1.f19b98p-4f, 0x1.1e52aap-3f, -0x1.55b172p-3f, 0x1.99da16p-3f, -0x1.fffe44p-3f, 0x1.5554fp-2f, -0.5f}));
    return log_end(p.x, fma(p.e, 0x1.62e43p-1f, fma(t, p.m, p.m)));
  }
  static float log10(float x) { return mul(log(x), 0x1.bcb7b2p-2f); }
  static float log2(float x) {
    const Parts p = parts(x, 0x3F3504F3u);
    const float t = poly(p.m, {0x1.8d64fep-4f, -0x1.58fe6p-3f, 0x1.5f9e54p-3f, -0x1.6e9c86p-3f, 0x1.a417e8p-3f, -0x1.ec7916p-3f, 0x1.277f32p-2f, -0x1.715492p-2f, 0x1.ec7094p-2f, -0x1.715476p-1f});
    return log_end(p.x, add(p.e, fma(p.m, 0x1.715476p+0f, mul(p.m, mul(p.m, t)))));
  }
  static float log1p(float x) {
    const uint32_t w = code(x), e = (code(add_rz(x, 1.0f)) - 0x3F400000u) & 0xFF800000u;
    if (w >= 0x7F800000u) {
      if (eq(x, 0.0f)) return -0.0f;
      if (int32_t(w) > int32_t(0xBF800000u)) return fma(x, kInf, kInf);
    }
    const float m = add(poly(word(0x40800000u - e), {0.25f, -1.0f}), word(w - e));
    const float t = mul(m, poly(m, {-0x1.737efp-5f, 0x1.b00024p-4f, -0x1.0ef1cp-3f, 0x1.28c8eap-3f, -0x1.54d1bap-3f, 0x1.995f3cp-3f, -0x1.000084p-2f, 0x1.5555ccp-2f, -0.5f}));
    return fma(mul(from_int(e), 0x1p-23f), 0x1.62e43p-1f, fma(t, m, m));
  }
  static float logb(float x) {
    const uint32_t w = code(abs(x));
    if (w < 0x00800000u) return eq(x, 0.0f) ? -kInf : from_int(uint32_t(-118) - clz(w));
    return w >= 0x7F800000u ? mul(x, x) : from_int((w >> 23) - 127u);
  }
  static float asinh(float x) {
    const float a = abs(x), s = fma(x, x, 1.0f);
    const bool large = gt(a, 0x1p23f);
    const float v = log1p(large ? a : fma(a, mul(a, unit_rcp(fma(s, unit_rsqrt(s), 1.0f))), a));
    return a != a ? v : signed_as(x, large ? add(v, 0x1.62e43p-1f) : v);
  }
  static float acosh(float x) {
    const float t = sub(x, 1.0f), s = fma(x, x, -1.0f), r = unit_rsqrt(s), q = mul(s, r);
    const bool large = code(t) > 0x4B000000u;
    const float root = eq(s, 0.0f) ? 0.0f : fma(fma(neg(q), q, s), mul(r, 0.5f), q);
    const float v = log1p(add(t, large ? -0x1.000002p+0f : root));
    return large ? add(v, 0x1.62e43p-1f) : v;
  }
  static float atanh(float x) {
    const float a = abs(x), r = unit_rcp(sub(1.0f, a));
    return mul(signed_as(x, 0.5f), log1p(gt(a, 0x1p+126f) ? -2.0f : mul(a, add(r, r))));
  }

  // Inverse trigonometry. Above 0.56 the half angle, whose sine is the root of (1 - a) / 2.
  static float half_angle(float a) {
    const float s = poly(a, {-0.5f, 0.5f}), r = unit_rsqrt(s), q = mul(r, s);
    return eq(a, 1.0f) ? 0.0f : fma(q, fma(q, mul(r, -0.5f), 0.5f), q);
  }
  static float asin(float x) {
    const float a = abs(x);
    const bool large = gt(a, 0x1.1eb852p-1f);
    const float t = large ? half_angle(a) : a, s = mul(t, t);
    const float v = fma(mul(s, poly(s, {0x1.9ba5eep-5f, 0x1.33952ep-6f, 0x1.7f21dp-5f, 0x1.32799ep-4f, 0x1.555808p-3f})), t, t);
    const float r = large ? fma(0x1.ddcb02p-1f, 0x1.aee9d6p+0f, mul(v, -2.0f)) : v;
    return r == r ? signed_as(x, r) : r;
  }
  static float acos(float x) {
    const float a = abs(x);
    const bool large = gt(a, 0x1.1eb852p-1f);
    const float t = signed_as(x, large ? half_angle(a) : a), s = mul(t, t);
    const float v = fma(mul(s, poly(s, {0x1.21d9dep-5f, 0x1.163576p-6f, 0x1.f80518p-6f, 0x1.6e4272p-5f, 0x1.3327b6p-4f, 0x1.55558cp-3f})), t, t);
    const float r = gt(x, 0x1.1eb852p-1f) ? v : fma(0x1.ddcb02p-1f, 0x1.aee9d6p+0f, large ? v : neg(v));
    return large ? add(r, r) : r;
  }
  static float atan(float x) {
    const float a = abs(x);
    const bool large = gt(a, 1.0f);
    const float t = large ? unit_rcp(a) : a, s = mul(t, t);
    const float v = fma(mul(s, poly(s, {0x1.412154p-9f, -0x1.d7c29ep-7f, 0x1.4672fcp-5f, -0x1.2914f4p-4f, 0x1.aed642p-4f, -0x1.223d1p-3f, 0x1.995ecp-3f, -0x1.55544ep-2f})), t, t);
    const float r = large ? fma(0x1.ddcb02p-1f, 0x1.aee9d6p+0f, neg(v)) : v;
    return a == a ? signed_as(x, r) : r;
  }

  // Roots
  static float cbrt(float x) {
    const float a = abs(x), r = unit_ex2(mul(lg2(a), -0x1.555556p-1f)), q = mul(a, r);
    const float v = fma(q, mul(fma(q, mul(r, neg(q)), 1.0f), 0x1.555556p-2f), q);
    return eq(add(x, x), x) ? add(x, x) : lt(x, 0.0f) ? neg(v) : v;
  }
  static float rcbrt(float x) {
    const float a = abs(x), r = unit_ex2(mul(lg2(a), -0x1.555556p-2f));
    const float v = fma(fma(mul(r, r), mul(r, neg(a)), 1.0f), mul(r, 0x1.555556p-2f), r);
    return eq(add(x, x), x) ? word(code(add(x, x)) ^ 0x7F800000u) : lt(x, 0.0f) ? neg(v) : v;
  }

  // Error functions
  // Toolkit as for expm1.
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float erf(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x);
    if (Toolkit == 13050) {
      if (!ge(a, 0x1.00f65p+0f)) return fma(poly(mul(x, x), {0x1.1b1c12p-14f, -0x1.90f4fap-11f, 0x1.510d82p-8f, -0x1.b7899ep-6f, 0x1.ce2576p-4f, -0x1.81271p-2f, 0x1.06eba8p-3f}), x, x);
      const float t = fma(poly(a, {0x1.1c936ep-14f, -0x1.e78e46p-11f, 0x1.c7c088p-8f, -0x1.336deep-5f, 0x1.40e556p-3f, 0x1.d431e6p-1f, 0x1.41e7d6p-1f}), x, x);
      return signed_as(x, sub(1.0f, unit_ex2(neg(abs(t)))));
    }
    if (!ge(a, 0x1.00c1fcp+0f)) return fma(poly(mul(x, x), {0x1.63d2d4p-14f, -0x1.ae9a4p-11f, 0x1.55abd4p-8f, -0x1.b837cep-6f, 0x1.ce315ep-4f, -0x1.812758p-2f, 0x1.06eba6p-3f}), x, x);
    const float t = fma(poly(a, {0x1.d69874p-14f, -0x1.5c00b6p-10f, 0x1.13233ep-7f, -0x1.49b334p-5f, 0x1.46aa32p-3f, 0x1.d369f2p-1f, 0x1.421428p-1f}), neg(a), neg(a));
    return signed_as(x, sub(1.0f, unit_ex2(t)));
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cuda_emu_erf(float x) { return erf<Toolkit>(x); }  // behind the macro erf, as cuda_emu_expm1
  // e^(a^2) * erfc(a) for a from 0 to 10.055
  static float erfc_scaled(float a) {
    const float r = unit_rcp(add(a, 4.0f)), q = mul(add(a, -4.0f), r);
    const float t = fma(r, fma(neg(q), a, fma(add(q, 1.0f), -4.0f, a)), q);
    const float p = poly(t, {0x1.d34122p-11f, 0x1.cdc0b6p-8f, -0x1.03f696p-6f, 0x1.2a6e76p-5f, -0x1.10f8b4p-4f, 0x1.8043aap-4f, -0x1.9da848p-4f, 0x1.16e9bcp-4f, 0x1.f7e2ep-7f, -0x1.1df1a8p-3f, 0x1.3ba592p+0f});
    const float d = unit_rcp(poly(a, {2.0f, 1.0f})), v = mul(p, d);
    return fma(sub(fma(a, mul(v, -2.0f), p), v), d, v);
  }
  static float erfc(float x) {
    const float a = abs(x), n = neg(a), s = mul(a, n), e = exp_near(s, 0x1.8000fep+23f);
    const float v = gt(a, 0x1.41c28fp+3f) ? 0.0f : mul(fma(e, fma(n, a, neg(s)), e), erfc_scaled(a));
    return lt(x, 0.0f) ? sub(2.0f, v) : v;
  }
  static float erfcx(float x) {
    const float a = abs(x);
    float v;
    if (lt(a, 0x1.41c28fp+3f)) v = erfc_scaled(a);
    else {
      const float r = div(0.25f, mul(a, 0.25f)), s = mul(r, r);
      v = mul(mul(r, 0x1.20dd76p-1f), poly(s, {6.5625f, -1.875f, 0.75f, -0.5f, 1.0f}));
    }
    if (!lt(x, 0.0f)) return v;
    const float s = mul_rz(a, a);
    const Scaled e = exp_parts(s, 0x1.77313ap-8f, 0x1.715476p+0f, 0x1.4ae0cp-26f);
    const float twice = fma(e.value, e.scale, mul(e.value, e.scale));
    return eq(twice, kInf) ? kInf : sub(fma(twice, fma(a, a, neg(s)), twice), v);
  }
  static float normcdf(float x) {
    if (gt(abs(x), 14.5f)) x = signed_as(x, 14.5f);
    const float high = mul(x, -0x1.6a09e6p-1f), low = fma(x, -0x1.9fcef4p-27f, fma(x, -0x1.6a09e6p-1f, neg(high))), t = add(high, low);
    float v = erfc(t);
    if (lt(x, -1.0f)) v = fma(mul(mul(t, -2.0f), v), add(sub(high, t), low), v);
    return mul(v, 0.5f);
  }
  // erfinv(x) / x from the logarithm of 1 - x^2
  static float erfinv_ratio(float log) {
    const float t = neg(log);
    return poly(t, {-0x1.14c6ep-32f, 0x1.43ec8ap-27f, -0x1.02dfb4p-23f, 0x1.d1f08cp-23f, 0x1.0e8554p-17f, -0x1.09b69ap-15f, -0x1.95fd42p-11f, 0x1.6b804ep-8f, 0x1.495c1ep-3f, 0x1.c5bf88p-1f});
  }
  static float erfinv(float x) {
    const float l = unit_lg2(fma(x, neg(x), 1.0f));
    if (!lt(l, -0x1.066666p+3f)) return mul(x, erfinv_ratio(l));
    const float t = neg(l), r = unit_rsqrt(t);
    return signed_as(x, eq(l, -kInf) ? kInf : mul(mul(r, t), poly(r, {-0x1.2e0942p-1f, -0x1.53754ap-1f, 0x1.98d5b8p+0f, -0x1.59b5dap-1f, -0x1.860a6ep-4f, 0x1.abb372p-1f})));
  }
  static float erfcinv(float x) {
    const float n = neg(x), other = add(2.0f, n);
    if (ge(x, 0x1.bda512p-9f) && le(x, 0x1.ff212ep+0f)) { const float v = erfinv_ratio(unit_lg2(mul(other, x))); return fma(v, n, v); }
    const bool large = gt(x, 1.0f);
    const float l = lg2(large ? other : x), t = neg(l), r = unit_rsqrt(t), q = eq(l, -kInf) ? kInf : mul(r, t);
    return mul(poly(r, {-0x1.f8e7e2p+5f, 0x1.fdf052p+6f, -0x1.c86c38p+6f, 0x1.e29b36p+5f, -0x1.5ca366p+4f, 0x1.9dea08p+2f, -0x1.d53c0ap+0f, -0x1.f0e3e8p-6f, 0x1.aa6eeap-1f}), large ? neg(q) : q);
  }
  static float normcdfinv(float x) { return fma(erfcinv(add(x, x)), -0x1.6a09e6p+0f, 0.0f); }

  // Two and more numbers
  struct Two { float high, low; };
  // log2 in two parts of x = m * 2^e, given m and e. `cubic` adds a term that pow has and tgamma has not.
  static Two log2_two(float m, float e, bool cubic) {
    const float f = add(m, -1.0f), r = unit_rcp(add(m, 1.0f)), q = mul(add(f, f), r), s = mul(q, q), d = sub(f, q);
    const float rest = mul(r, fma(neg(q), f, add(d, d))), series = mul(poly(s, {0x1.5865c8p-11f, 0x1.a5cfb6p-9f, 0x1.2776e6p-6f, 0x1.ec709ep-4f}), s);
    const float h = fma(q, 0x1.715476p+0f, e);
    float l = fma(q, 0x1.4abc68p-26f, fma(rest, 0x1.715476p+0f, fma(q, 0x1.715476p+0f, sub(e, h))));
    if (cubic) l = fma(mul(series, 3.0f), rest, l);
    l = fma(series, q, l);
    const float high = add(h, l);
    return {high, add(l, neg(add(high, neg(h))))};
  }
  // 2^(n + low), in two steps so that a subnormal result rounds once
  static float exp2_two(float n, float low) {
    const float k = nearest(n), t = add(low, sub(n, k));
    const uint32_t bias = gt(k, 0.0f) ? 0u : 0x83000000u;
    const float p = poly(t, {0x1.3f971cp-13f, 0x1.5f0bdap-10f, 0x1.3b30acp-7f, 0x1.c6af76p-5f, 0x1.ebfbd8p-3f, 0x1.62e43p-1f, 1.0f});
    return mul(mul(p, word(bias + 0x7F000000u)), word((to_int(k) << 23) - bias));
  }
  static float pow(float x, float y) {
    if (eq(x, 1.0f) || eq(y, 0.0f)) return 1.0f;
    const float a = abs(x), b = abs(y);
    if (a != a || b != b) return add(x, y);
    const float half = whole(mul(y, 0.5f));
    const bool odd = eq(abs(sub(y, add(half, half))), 1.0f);
    if (eq(x, 0.0f) || eq(a, kInf)) {
      uint32_t w = code(add(x, x));
      if (lt(y, 0.0f)) w ^= 0x7F800000u;
      return word(odd ? w : w & 0x7FFFFFFFu);
    }
    if (eq(x, -1.0f) && eq(b, kInf)) return 1.0f;
    const bool low = !FTZ && lt(a, 0x1p-126f);
    const uint32_t w = code(low ? mul(a, 0x1p24f) : a), e = (w - 0x3F3504F3u) & 0xFF800000u;
    const Two l = log2_two(word(w - e), fma(from_int(e), 0x1p-23f, low ? -24.0f : 0.0f), true);
    const float n = mul(l.high, y);
    const float v = gt(abs(n), 152.0f) ? lt(n, 0.0f) ? 0.0f : kInf : exp2_two(n, fma(l.low, y, fma(l.high, y, neg(n))));
    if (!lt(x, 0.0f)) return v;
    return !eq(y, down(y)) ? word(0x7FFFFFFFu) : odd ? neg(v) : v;
  }
  static float atan2(float y, float x) {
    const float a = abs(y), b = abs(x), sum = add(a, b);
    if (sum != sum) return sum;
    const bool steep = gt(a, b), left = code(x) >> 31;
    const float large = steep ? a : b, t = div_rn(steep ? b : a, large), s = mul(t, t);
    const float v = fma(mul(s, poly(s, {0x1.66e216p-9f, -0x1.00ee9p-6f, 0x1.59b564p-5f, -0x1.325a2p-4f, 0x1.b3d4d8p-4f, -0x1.22f962p-3f, 0x1.9979cp-3f, -0x1.5554fap-2f})), t, t);
    float r = steep ? fma(0x1.ddcb02p-1f, 0x1.aee9d6p+0f, neg(v)) : v;
    if (left) r = fma(steep ? 0x1.ddcb02p-1f : 0x1.ddcb02p+0f, 0x1.aee9d6p+0f, steep ? v : neg(v));
    if (eq(b, a)) r = left ? 0x1.2d97c8p+1f : 0x1.921fb6p-1f;
    if (eq(large, 0.0f)) r = left ? 0x1.921fb6p+1f : 0.0f;
    return signed_as(y, r);
  }

  // The rest of |x| / |y| cut to a whole number, twice that, which can be normal where the rest is flushed, and the whole number's last bits
  struct Division { float rest, twice; uint32_t quotient; };
  static Division divide(float a, float b) {
    typedef Operations<false> Keep;
    if (lt(a, b)) return {a, add(a, a), 0};
    const float far = mul(b, 0x1p23f);
    if (le(a, far)) {
      float n = whole(div(a, b));
      const float r = Keep::fma(neg(b), n, a);
      if (code(r) >= code(b)) {  // the estimate is off by up to two; a negative rest has a large word
        if (code(r) >= 0x80000001u) n = lt(r, neg(b)) ? add(add(n, -1.0f), -1.0f) : add(n, -1.0f);
        else {
          n = add(n, 1.0f);
          if (ge(r, add(b, b))) n = ge(fma(b, -3.0f, r), 0.0f) ? add(add(n, 1.0f), 1.0f) : add(n, 1.0f);
        }
      }
      return {fma(neg(b), n, a), Keep::fma(2.0f, Keep::fma(neg(b), n, a), 0.0f), to_uint(n)};
    }
    const uint32_t w = code(a), v = code(far), exponent = v & 0xFF800000u;
    const float d = word((v & 0x7FFFFFu) | 0x3F800000u), r = unit_rcp(d);
    float m = word((w & 0x7FFFFFu) | 0x3F800000u);
    uint32_t left = (w - exponent + 0x0B800000u) & 0xFF800000u, quotient = 0;
    while (left && code(m)) {  // 23 bits at a time
      const uint32_t step = left < 0x0B800000u ? left : 0x0B800000u;
      const float t = word(code(m) + step), q = mul(r, t), better = fma(fma(neg(d), q, t), r, q);
      const float n = whole(fma_rz(fma(neg(d), better, t), r, better));
      m = fma(neg(d), n, t);
      left -= step;
      quotient = (quotient << (step >> 23)) + to_uint(n);
    }
    quotient <<= (left < 0x1FFFFFFu ? left : 0x1FFFFFFu) >> 23;
    const float scale = !gt(b, 0.0f) || w > 0x7F7FFFFFu ? word(0x7FFFFFFFu) : word(exponent);
    return {mul(scale, mul(m, 0x1p-23f)), mul(scale, mul(m, 0x1p-22f)), quotient};
  }
  static float fmod(float x, float y) {
    const float r = divide(abs(x), abs(y)).rest;
    return r == r ? signed_as(x, r) : r;
  }
  static float remquo(float x, float y, int* quo) {
    const float b = abs(y);
    Division d = divide(abs(x), b);
    if (gt(d.twice, b) || (eq(d.twice, b) && (d.quotient & 1u))) {
      d.rest = lt(d.rest, 0x1p-126f) ? mul(fma(b, -2.0f, d.twice), 0.5f) : sub(d.rest, b);
      ++d.quotient;
    }
    const int last = int(d.quotient & 7u);
    *quo = d.rest != d.rest ? 0 : (code(x) ^ code(y)) >> 31 ? -last : last;
    return code(x) >> 31 && d.rest == d.rest ? neg(d.rest) : d.rest;
  }
  static float remainder(float x, float y) { int quo; return remquo(x, y, &quo); }

  // Lengths: the numbers from the largest on, scaled by an even power of two near it
  static float squares(float s, float scale, float v) { v = mul(v, scale); return fma(v, v, s); }
  static uint32_t binade(float largest) { return code(largest) & 0xFE000000u; }
  static float scale_of(float largest) { return word(binade(largest) ^ 0x7E800000u); }
  static float length(float largest, float s) { return mul(O::sqrt(s), word(binade(largest) | 0x00800000u)); }
  static float hypot(float x, float y) {
    const uint32_t a = code(abs(x)), b = code(abs(y));
    const float low = word(a < b ? a : b), high = word(a < b ? b : a), k = scale_of(high), t = mul(low, k);
    if (eq(low, kInf)) return kInf;
    return eq(low, 0.0f) ? high : length(high, squares(mul(t, t), k, high));
  }
  static float rhypot(float x, float y) {
    const uint32_t a = code(abs(x)), b = code(abs(y));
    const float low = word(a < b ? a : b), high = word(a < b ? b : a), k = scale_of(high), t = mul(low, k);
    return eq(low, kInf) ? 0.0f : mul(rsqrt(squares(mul(t, t), k, high)), k);
  }
  static float norm3d(float x, float y, float z, bool inverse = false) {
    const float a = abs(x), b = abs(y), c = abs(z), sum = add(add(a, b), c), ab = max(a, b), high = max(ab, c), k = scale_of(high), t = mul(min(ab, c), k);
    const float s = squares(squares(mul(t, t), k, min(a, b)), k, high);
    if (eq(high, kInf)) return inverse ? 0.0f : kInf;
    if (inverse) return sum != sum ? sum : mul(rsqrt(s), k);
    return gt(sum, high) ? length(high, s) : sum;
  }
  static float norm4d(float x, float y, float z, float u, bool inverse = false) {
    const float a = abs(x), b = abs(y), c = abs(z), d = abs(u), sum = add(c, add(add(a, b), d)), ab = max(a, b), abc = max(ab, c), high = max(abc, d);
    const float k = scale_of(high), t = mul(min(abc, d), k), s = squares(squares(squares(mul(t, t), k, min(ab, c)), k, min(a, b)), k, high);
    if (eq(high, kInf)) return inverse ? 0.0f : kInf;
    if (inverse) return sum != sum ? sum : mul(rsqrt(s), k);
    return gt(sum, high) ? length(high, s) : sum;
  }
  static float rnorm3d(float x, float y, float z) { return norm3d(x, y, z, true); }
  static float rnorm4d(float x, float y, float z, float u) { return norm4d(x, y, z, u, true); }

  // A vector of any size
  struct Sum { float largest, scale, rest, all; };
  // The first component is read whatever dim is, as in CUDA. The first of the largest ones is added last.
  static Sum sum_of(int dim, const float* p) {
    float m = abs(p[0]);
    for (int i = 1; i < dim; ++i) m = max(abs(p[i]), m);
    const float k = scale_of(m), top = mul(m, k);
    float s = 0.0f;
    bool left_out = false;
    for (int i = 0; i < dim; ++i) {
      const float t = mul(abs(p[i]), k);
      if (!left_out && eq(t, top)) left_out = true;
      else s = fma(t, t, s);
    }
    return {m, k, s, fma(top, top, s)};
  }
  static float norm(int dim, const float* p) {
    const Sum s = sum_of(dim, p);
    return eq(s.rest, 0.0f) || eq(s.largest, kInf) ? s.largest : length(s.largest, s.all);
  }
  static float rnorm(int dim, const float* p) {
    const Sum s = sum_of(dim, p);
    return eq(s.largest, kInf) ? 0.0f : mul(rsqrt(s.all), s.scale);
  }

  // Squares and products of |n|, then one reciprocal: 0 as soon as x^|n| overflows
  static float powi(float x, int n) {
    uint32_t left = n < 0 ? 0u - uint32_t(n) : uint32_t(n);  // 2^31 for the least int
    float v = left & 1u ? mul(1.0f, x) : 1.0f;
    while (left >>= 1) {
      x = mul(x, x);
      if (left & 1u) v = mul(v, x);
    }
    return n < 0 ? div_rn(1.0f, v) : v;
  }

  // Parts of a number
  // Whole numbers. The C library's differ at 0 and NaN from one processor to another, and its lrintf follows the rounding mode.
  static int ilogb(float x) {
    const uint32_t a = code(abs(x));
    if (a == 0u || a > 0x7F800000u) return -2147483647 - 1;
    if (a == 0x7F800000u) return 2147483647;
    return a < 0x00800000u ? -118 - int(clz(a)) : int(a >> 23) - 127;
  }
  // To the nearest whole number, a half to the even one or away from zero. Past the range the nearest end of it, and for a NaN the least number.
  template <bool EVEN> static int64_t to_int64(float x) {
    const uint32_t w = code(x), a = w & 0x7FFFFFFFu, e = a >> 23;
    const int64_t least = -9223372036854775807ll - 1;
    if (a > 0x7F800000u) return least;
    if (e >= 190u) return w >> 31 ? least : 9223372036854775807ll;  // from 2^63 on
    if (e < 126u) return 0;                                        // below 1/2
    const uint64_t m = (a & 0x007FFFFFu) | 0x00800000u;
    uint64_t v;
    if (e >= 150u) {
      v = m << (e - 150u);
    } else {
      const uint32_t cut = 150u - e, rest = uint32_t(m) & ((1u << cut) - 1u), half = 1u << (cut - 1u);
      v = m >> cut;
      v += EVEN ? rest > half || (rest == half && (v & 1u)) : rest >= half;
    }
    return w >> 31 ? -int64_t(v) : int64_t(v);
  }
  static float ldexp(float x, int n) {
    n = n < -278 ? -278 : n > 278 ? 278 : n;
    if (n > -101 && n < 101) return mul(mul(mul(mul(x, word(uint32_t(n + 127) << 23)), 1.0f), 1.0f), 1.0f);
    const uint32_t all = uint32_t(n + 508), quarter = all >> 2;  // four factors, each with a quarter of the exponent
    const float q = word(quarter << 23);
    return mul(mul(mul(mul(x, word((quarter * 509u + all) << 23)), q), q), q);
  }
  static float frexp(float x, int* exponent) {
    const float a = abs(x);
    const bool low = lt(a, 0x1p-126f);
    const float v = low ? mul(x, 0x1p24f) : x;
    const uint32_t e = code(v) >> 23 & 255u;
    if (eq(a, 0.0f) || e == 255u) { *exponent = 0; return add(v, v); }
    *exponent = int(e) - (low ? 150 : 126);
    return word((code(v) & 0x807FFFFFu) | 0x3F000000u);
  }
  static float modf(float x, float* n) {
    *n = whole(x);
    return eq(x, *n) ? word(code(x) & 0x80000000u) : sub(x, *n);
  }
  static float nextafter(float x, float y) {
    if (x != x || y != y) return add(x, y);
    x = O::in(x), y = O::in(y);
    if (((code(x) | code(y)) & 0x7FFFFFFFu) == 0u) return y;
    if (x == 0.0f) return signed_as(y, word(FTZ ? 0x00800000u : 1u));
    return x == y ? x : O::in(word((x < y) == (x < 0.0f) ? code(x) - 1u : code(x) + 1u));
  }
  static float copysign(float x, float y) { return signed_as(y, x); }
  static float fmax(float x, float y) { return max(x, y); }
  static float fmin(float x, float y) { return min(x, y); }
  static float scalbn(float x, int n) { return ldexp(x, n); }
  static float scalbln(float x, long n) { return ldexp(x, n < -278 ? -278 : n > 278 ? 278 : int(n)); }
  static float fdim(float x, float y) { return le(x, y) ? 0.0f : sub(x, y); }
  static void sincos(float x, float* s, float* c) { const Quarter q = quarter(x); *s = wave(q, q.k); *c = wave(q, q.k + 1u); }
  static void sincospi(float x, float* s, float* c) { *s = sinpi(x); *c = cospi(x); }

  // Bessel functions. Up to some x a polynomial about each zero, whose value is in two parts, and beyond that a cosine whose phase and height are polynomials in 1 / x.
  // Toolkit is the CUDART_VERSION whose sequence it is, 13000 or 13050.
  static float about(float x, float zero, float low) { return add(add(x, zero), low); }
  static float swing(float x, float height, float phase, float shift) {
    const Quarter q = quarter(phase);
    const float t = add(q.rest, fma(from_int(q.k & 3u), 0x1.921fb6p+0f, shift));
    const uint32_t k = O::to_int_near(mul(t, 0x1.45f306p-1f));
    const float n = from_int(k);
    return mul(mul(height, mul(rsqrt(x), 0x1.988454p-1f)), wave({fma(n, -0x1.4442dp-24f, fma(n, -0x1.921fb4p+0f, t)), k}, k + 1u));
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float j0(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x);
    if (Toolkit == 13050 && le(a, 0x1.6a09e6p-12f)) return 1.0f;
    if (le(a, 8.0f)) {
      const float t = about(a, -0x1.33d152p+1f, -0x1.d2e366p-24f);
      const float p = mul(t, poly(t, {-0x1.6771cep-50f, -0x1.595366p-44f, 0x1.7e1c3p-39f, -0x1.a82f02p-38f, -0x1.d21e7p-32f, 0x1.4060b6p-31f, 0x1.f2e286p-25f, 0x1.eedf0ap-30f, -0x1.6dbf8cp-18f, -0x1.eccb92p-18f, 0x1.3c5bd6p-12f, 0x1.95c668p-11f, -0x1.dd5436p-8f, -0x1.b4ee8ep-6f}));
      return mul(about(a, -0x1.14eb56p+3f, -0x1.999bdap-22f), mul(about(a, -0x1.6148f6p+2f, 0x1.34f46ep-24f), p));
    }
    if (eq(a, kInf)) return 0.0f;
    const float r = unit_rcp(a), s = mul(r, r);
    return swing(a, poly(s, {0x1.adfd26p+1f, -0x1.076f84p-1f, 0x1.a767e6p-4f, -0x1.ffff6cp-5f, 1.0f}),
                 fma(poly(s, {0x1.23c012p+0f, -0x1.a4825ap-3f, 0x1.0a9da2p-4f, -0x1.fffffep-4f}), r, a), -0x1.921fb6p-1f);
  }
  static float j1_positive(float a) {
    if (le(a, 8.0f)) {
      const float t = about(a, -0x1.ea7558p+1f, 0x1.4a121ep-24f);
      const float p = poly(t, {0x1.5e68c6p-44f, 0x1.037e84p-40f, -0x1.c43d82p-36f, -0x1.bbbdfep-33f, 0x1.36193ap-28f, 0x1.d022e6p-26f, -0x1.1f1b9p-21f, -0x1.3cca7ap-19f, 0x1.59b38ap-15f, 0x1.f3d62p-14f, -0x1.d9d738p-10f, -0x1.4edffap-9f, 0x1.0e7326p-5f});
      return mul(a, mul(t, mul(about(a, -0x1.c0ff6p+2f, 0x1.8971b6p-23f), p)));
    }
    if (eq(a, kInf)) return 0.0f;
    const float r = unit_rcp(a), s = mul(r, r);
    return swing(a, poly(s, {-0x1.05966ep+2f, 0x1.7fefd2p-1f, -0x1.8b175cp-3f, 0x1.7fff16p-3f, 1.0f}),
                 fma(poly(s, {-0x1.947744p+0f, 0x1.72295ap-2f, -0x1.4fe5d8p-3f, 0x1.7ffffap-2f}), r, a), -0x1.2d97c8p+1f);
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float j1(float x) {  // the same in both
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x), v = j1_positive(a), r = lt(x, 0.0f) ? neg(v) : v;
    return lt(a, 0x1.4484cp-100f) ? signed_as(x, r) : r;
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float y0(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x);
    if (lt(x, 0.0f)) return word(0x7FFFFFFFu);
    if (le(a, 0x1.c982ecp-2f)) return fma(eq(a, 0.0f) ? -kInf : mul(log(a), 0x1.45f306p-1f), j0<Toolkit>(a), poly(mul(a, a), {0x1.b7cb58p-24f, -0x1.3e936cp-17f, 0x1.1a62p-11f, -0x1.075b1cp-6f, 0x1.6bbcb4p-3f, -0x1.2e4d6ap-4f}));
    if (le(a, 0x1.ecf5fp+0f)) {
      const float t = about(a, -0x1.c982ecp-1f, 0x1.cafa06p-27f);
      return mul(t, poly(t, {0x1.bb9166p-6f, -0x1.04ae98p-3f, 0x1.fe5992p-3f, -0x1.17e536p-2f, 0x1.b79d26p-3f, -0x1.7189fep-3f, 0x1.84ee9ap-3f, -0x1.a4b964p-3f, 0x1.c1e87ap-3f, -0x1.cf228ap-3f, 0x1.c3a494p-3f, -0x1.f7e35ap-2f, 0x1.c24376p-1f}));
    }
    if (le(a, 0x1.61663cp+2f)) {
      const float t = about(a, -0x1.fa9534p+1f, -0x1.b30ad4p-24f);
      return mul(t, poly(t, {-0x1.93ba7ep-23f, -0x1.bc4c0ep-23f, -0x1.0ae0c8p-18f, 0x1.aa8c2p-15f, 0x1.959daep-13f, -0x1.1e3418p-9f, -0x1.c0fe5cp-8f, 0x1.df6d6ap-5f, 0x1.a09be2p-5f, -0x1.9c3426p-2f}));
    }
    if (le(a, 0x1.14ef3p+3f)) {
      const float t = about(a, -0x1.c581dcp+2f, -0x1.39c84p-24f);
      return mul(t, poly(t, {0x1.219d7cp-21f, 0x1.53b4d8p-19f, -0x1.80a98p-15f, -0x1.263156p-13f, 0x1.1d3242p-9f, 0x1.b2e9aap-9f, -0x1.8969aep-5f, -0x1.5aef32p-6f, 0x1.334ccap-2f}));
    }
    if (eq(a, kInf)) return 0.0f;
    const float r = unit_rcp(a), s = mul(r, r);
    return swing(a, poly(s, {-0x1.98d3e6p-2f, 0x1.a1abep-4f, -0x1.fff0aap-5f, 1.0f}), fma(poly(s, {0x1.199ac2p+0f, -0x1.a1a638p-3f, 0x1.0a8f06p-4f, -0x1.fffff6p-4f}), r, a), -0x1.2d97c8p+1f);
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float y1(float x) {  // the same in both
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x);
    if (lt(x, 0.0f)) return word(0x7FFFFFFFu);
    if (lt(a, 0x1p-126f)) return div_rn(-0x1.45f306p-1f, a);
    if (le(a, 0x1.b2d588p+0f)) {
      const float v = fma(lt(a, 0x1.4484cp-100f) ? abs(j1_positive(a)) : j1_positive(a), log(a), div_rn(-1.0f, a));
      return fma(poly(mul(a, a), {0x1.28c598p-27f, -0x1.0a4fb4p-20f, 0x1.2c7d2ap-14f, -0x1.835b96p-9f, 0x1.bd3976p-5f, -0x1.918662p-3f}), a, mul(v, 0x1.45f306p-1f));
    }
    if (le(a, 0x1.e81ddcp+1f)) {
      const float t = about(a, -0x1.193beep+1f, 0x1.6401b8p-24f);
      return mul(t, poly(t, {-0x1.13c53ap-16f, 0x1.0c951p-13f, -0x1.e1561ap-12f, 0x1.1ec204p-10f, -0x1.58e08ap-9f, 0x1.e6bbeep-8f, -0x1.3a12f8p-8f, -0x1.0d2d14p-5f, -0x1.e56fbep-4f, 0x1.0aa484p-1f}));
    }
    if (le(a, 0x1.c0d26ep+2f)) {
      const float t = about(a, -0x1.5b7fe4p+2f, -0x1.d0f606p-23f);
      return mul(t, poly(t, {0x1.7cafap-26f, -0x1.11482cp-21f, -0x1.7f1428p-19f, 0x1.84fc04p-15f, 0x1.337638p-13f, -0x1.1be3fap-9f, -0x1.10a312p-8f, 0x1.a15d82p-5f, 0x1.00b9f8p-5f, -0x1.5c7c56p-2f}));
    }
    if (le(a, 0x1.4585c6p+3f)) {
      const float t = about(a, -0x1.13127ap+3f, -0x1.cc2d36p-22f);
      return mul(t, poly(t, {0x1.19e706p-21f, 0x1.05205cp-19f, -0x1.6ebee2p-15f, -0x1.b3f55p-14f, 0x1.07a334p-9f, 0x1.3ce6dap-9f, -0x1.6395cap-5f, -0x1.02b36cp-6f, 0x1.15f994p-2f}));
    }
    if (eq(a, kInf)) return 0.0f;
    const float r = unit_rcp(a), s = mul(r, r);
    return swing(a, poly(s, {0x1.4cfecp-1f, -0x1.89572p-3f, 0x1.7ffd7ep-3f, 1.0f}), fma(poly(s, {-0x1.c9c356p+0f, 0x1.76e756p-2f, -0x1.4ff6dcp-3f, 0x1.7ffffep-2f}), r, a), -0x1.f6a7a2p+1f);
  }
  // p * e^a, with e^(a / 2) - 1 so that nothing overflows early
  template <int Toolkit> static float grown(float a, float p) {
    const float h = mul(a, 0.5f), e = expm1<Toolkit>(h);
    return add(mul(mul(p, e), add(e, 2.0f)), p);
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cyl_bessel_i0(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x);
    if (ge(a, 9.0f) && !eq(a, kInf)) {
      const float r = unit_rcp(a);
      return grown<Toolkit>(a, mul(poly(r, {0x1.65174cp-2f, -0x1.65961ap-8f, 0x1.112e0ep-5f, 0x1.c8efc4p-6f, 0x1.988a4ap-5f, 0x1.988452p-2f}), unit_rsqrt(a)));
    }
    return poly(mul(a, a), {0x1.6e5202p-63f, 0x1.0b56ecp-56f, 0x1.811024p-47f, 0x1.489db6p-39f, 0x1.041228p-31f, 0x1.231ab4p-24f, 0x1.c72338p-18f, 0x1.c71becp-12f, 0x1.000004p-6f, 0.25f, 1.0f});
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float cyl_bessel_i1(float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    const float a = abs(x), s = mul(x, x);
    if (ge(a, 0x1.02b852p+3f) && !eq(a, kInf)) {
      const float r = unit_rcp(a);
      return signed_as(x, grown<Toolkit>(a, mul(poly(r, {-0x1.0179a8p-1f, 0x1.d27a5cp-6f, -0x1.8f404ap-5f, -0x1.7c3d52p-5f, -0x1.326696p-3f, 0x1.988456p-2f}), unit_rsqrt(a))));
    }
    const float p = poly(s, {0x1.9af7bap-59f, 0x1.8a9582p-52f, 0x1.6e19p-43f, 0x1.23858ap-35f, 0x1.852d5cp-28f, 0x1.6bfffcp-21f, 0x1.c71f2ap-15f, 0x1.55552ep-9f, 0x1.000002p-4f});
    return fma(x, mul(s, p), mul(x, 0.5f));
  }

  // Gamma functions
  static float lgamma(float x) {
    const float a = abs(x);
    float v;
    if (ge(a, 3.0f) || a != a) {
      if (ge(a, 0x1.f33334p+2f) || a != a) {
        const float r = unit_rcp(a), s = mul(r, r), half = mul(mul(log(a), 0.5f), add(a, -0.5f));
        v = eq(a, kInf) ? kInf : add(sub(half, a), add(half, fma(poly(s, {0x1.97ceaap-11f, -0x1.6c12a6p-9f, 0x1.555546p-4f}), r, 0x1.d67f1cp-1f)));
      } else {
        const float t = add(a, -3.0f);
        v = fma(poly(t, {-0x1.7671f6p+9f, -0x1.81edfp+13f, -0x1.40cacp+15f, -0x1.796d54p+15f, -0x1.175cb4p+17f}), unit_rcp(poly(t, {1.0f, -0x1.03404p+8f, -0x1.50c97p+13f, -0x1.6a0d0cp+16f, -0x1.9308cap+17f})), t);
      }
    } else if (ge(a, 1.5f)) {
      const float t = add(a, -2.0f);
      v = mul(t, poly(t, {0x1.a00ff4p-15f, -0x1.cf4004p-13f, 0x1.1bcdf8p-11f, -0x1.3bc1c4p-10f, 0x1.7a0b6ep-9f, -0x1.e3d62p-8f, 0x1.51345p-6f, -0x1.13e034p-4f, 0x1.4a34ccp-2f, 0x1.b0ee6p-2f}));
    } else if (ge(a, 0x1.666666p-1f)) {
      const float t = sub(1.0f, a);
      v = mul(t, poly(t, {0x1.77deecp-5f, 0x1.a8eaeep-4f, 0x1.f700f2p-4f, 0x1.052b6ap-3f, 0x1.254ecap-3f, 0x1.5ad0cep-3f, 0x1.a8c57ep-3f, 0x1.1514e4p-2f, 0x1.9a4d48p-2f, 0x1.a51a64p-1f, 0x1.2788dp-1f}));
    } else {
      const float t = mul(a, poly(a, {0x1.d6390cp-9f, -0x1.6690fp-8f, -0x1.6d95dep-5f, 0x1.56aaaap-3f, -0x1.592d8ep-5f, -0x1.4fcdd6p-1f, 0x1.2788c6p-1f}));
      v = neg(log(fma(t, a, a)));
    }
    if (ge(x, 0.0f)) return v;
    if (eq(a, down(a))) return kInf;
    if (lt(a, 0x1.d83c94p-64f)) return neg(log(a));
    const float n = nearest(add(a, a));
    const float s = abs(wave({mul(fma(n, -0.5f, a), 0x1.921fb6p+1f), 0}, to_int(n)));
    return sub(sub(0x1.250d04p+0f, log(mul(a, s))), v);
  }
  static float tgamma(float x) {
    const float a = abs(x);
    float v;
    if (ge(a, 1.5f) || a != a) {
      // Stirling's series: a^(a - 1/2) / e^a with a logarithm and an exponent in two parts
      const bool negative = lt(x, 0.0f);
      const float b = gt(a, 0x1.48ccccp+5f) ? 0x1.48ccccp+5f : x, c = abs(b);
      const uint32_t w = code(c), e = (w - 0x3F3504F3u) & 0xFF800000u;
      const Two l = log2_two(word(w - e), fma(from_int(e), 0x1p-23f, 0.0f), false);
      const float y = add(c, -0.5f), p = mul(l.high, y), p_low = fma(l.low, y, fma(l.high, y, neg(p)));
      const float z = mul(0x1.715476p+0f, c), z_low = fma(c, 0x1.4ae0cp-26f, fma(c, 0x1.715476p+0f, neg(z)));
      float n = add(p, neg(z));
      const float back = add(n, z);
      float n_low = add(sub(p_low, z_low), add(add(p, neg(back)), add(neg(z), neg(add(n, neg(back))))));
      if (negative) n_low = neg(n_low), n = gt(c, 33.0f) ? sub(48.0f, n) : neg(n);
      const float g = mul(exp2_two(n, n_low), 0x1.40d932p+1f);
      const float j = unit_rcp(c);
      const float tail = mul(j, poly(j, {0x1.1ef2e2p-14f, -0x1.a87dbp-15f, -0x1.bb4d7cp-12f, 0x1.04157cp-10f, -0x1.2415fap-12f, -0x1.5e9ac8p-9f, 0x1.c70e64p-9f, 0x1.555558p-4f}));
      if (!negative) return fma(tail, g, g);
      // Reflection, with the product in two parts
      const float o = nearest(add(c, c)), u = fma(tail, b, b), sine = half_turns(fma(o, -0.5f, c), to_int(o));
      const float us = mul(u, sine), us_low = fma(u, sine, neg(us)), inverse = div(1.0f, us);
      v = mul(fma(g, inverse, mul(g, mul(us_low, mul(inverse, neg(inverse))))), 0.5f);
      if (gt(c, 33.0f)) v = mul(v, 0x1p-48f);
    } else {
      const float t = eq(x, 0.0f) ? x : sub(x, nearest(x));
      const float s = mul(lt(x, -0.5f) ? x : 1.0f, le(x, 0.5f) ? t : 1.0f);
      const float p = poly(t, {-0x1.193eccp-10f, 0x1.d207aep-8f, -0x1.3c016p-7f, -0x1.598a44p-5f, 0x1.551366p-3f, -0x1.58180ap-5f, -0x1.4fcf44p-1f, 0x1.2788dp-1f});
      v = div(1.0f, fma(fma(p, s, 0.0f), t, s));
      if (!lt(x, 0.0f)) return v;
    }
    if (eq(x, whole(x))) return word(0x7FFFFFFFu);
    return lt(x, -0x1.48ccccp+5f) && (to_int(x) & 1u) ? 0.0f : v;
  }

  // Whole numbers
  static float floor(float x) { return down(x); }
  static float ceil(float x) { return up(x); }
  static float trunc(float x) { return whole(x); }
  static float rint(float x) { return nearest(x); }
  static float nearbyint(float x) { return nearest(x); }
  static float round(float x) { return whole(add_rz(x, signed_as(x, 0.5f))); }
  // Bessel functions of any order
  static float zero_like(int n, float x) { return n & 1 ? signed_as(x, 0.0f) : 0.0f; }

  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float jn(int n, float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    if (n == 0) return j0<Toolkit>(x);
    if (n == 1) return j1<Toolkit>(x);
    if (n < 0) return word(0x7FFFFFFFu);
    if (Toolkit == 13050 && eq(x, 0.0f)) return zero_like(n, x);
    const float a = abs(x);
    if (gt(a, float(uint32_t(n) + (n > 4)))) {  // up from orders 0 and 1
      const float t = div_rn(2.0f, x);
      float at = j1<Toolkit>(x), before = j0<Toolkit>(x);
      for (int k = 1; k < n; ++k) {
        const float next = fma(mul(at, float(k)), t, neg(before));
        before = at, at = next;
      }
      return at;
    }
    return down<Toolkit>(n, x);
  }
  // Down from an order where the value is taken as 1, and divided by J0 + 2 * (J2 + J4 + ...), which is 1
  template <int Toolkit> static float down(int n, float x) {
    const float root = sqrt(Toolkit == 13050 ? float(uint64_t(n) * 40u) : float(uint32_t(n) * 40u));
    const int from = int(uint32_t(n) + uint32_t(root));
    if (Toolkit == 13050 && lt(abs(x), mul(float(uint32_t(from) & ~1u), 1e-14f))) return product(n, x);
    if (Toolkit == 13050 ? (uint32_t(from) & ~1u) == 0 : from < 2) return -0.0f;
    float at = 1.0f, above = 0.0f, found = 0.0f, sum = 0.0f;
    for (uint32_t k = uint32_t(from) & ~1u; k > 0; --k) {
      const float order = float(k);
      float next = fma(at, div_rn(add(order, order), x), neg(above));  // one rounding: ptxas joins the two operations of the PTX
      if (gt(abs(next), 1e15f)) {
        next = mul(next, 1e-15f), at = mul(at, 1e-15f);
        found = mul(found, 1e-15f), sum = mul(sum, 1e-15f);
      }
      above = at, at = next;
      if (k - 1 == uint32_t(n)) found = at;
      if (k & 1u) sum = fma(at, 2.0f, sum);
    }
    return div_rn(found, sub(sum, at));
  }
  // (x / 2)^n / n!
  static float product(int n, float x) {
    const float half = mul(x, 0.5f);
    float v = 1.0f;
    for (int k = 1; k <= n && !eq(v, 0.0f); ++k) v = mul(v, div_rn(half, float(k)));
    return eq(v, 0.0f) ? zero_like(n, x) : v;
  }
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static float yn(int n, float x) {
    static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
    if (n == 0) return y0<Toolkit>(x);
    if (n == 1) return y1<Toolkit>(x);
    if (n < 0 || !ge(x, 0.0f)) return word(0x7FFFFFFFu);
    const float a = abs(x);
    if (lt(a, 0x1p-126f)) return div_rn(-1e9f, a);
    const float t = div_rn(2.0f, x);
    float at = y1<Toolkit>(x), before = y0<Toolkit>(x);
    for (int k = 1; k < n; ++k) {
      const float next = fma(mul(t, float(k)), at, neg(before));
      before = at, at = next;
    }
    return at != at ? -kInf : at;  // infinity minus infinity on the way
  }
};

typedef Device<fast_math::kFtz> Functions;
// logb and ilogb of an FP64 number, as in CUDA 13.0 and 13.5. -ftz=true has no part in them. A NaN keeps its sign and payload and gets quiet; ilogb gives the least int for it, and for 0.
struct Fp64 {
  static int exponent(uint64_t a) { return a < 0x0010000000000000u ? -1011 - __builtin_clzll(a) : int(a >> 52) - 1023; }  // of a word a that is not 0
  static double logb(double x) {
    const uint64_t w = bits<uint64_t>(x), a = w & 0x7FFFFFFFFFFFFFFFu;
    if (a >= 0x7FF0000000000000u) return bits<double>(a == 0x7FF0000000000000u ? a : w | 0x0008000000000000u);
    return a ? double(exponent(a)) : -__builtin_inf();
  }
  // Each step of the GB10's FP64 sequence of CUDA 13.0 and 13.5, rounded as the GPU rounds it, NaNs as it passes them.
  static double add(double x, double y) { return rounding::add<rounding::F64, rounding::rn>(x, y); }
  static double sub(double x, double y) { return rounding::sub<rounding::F64, rounding::rn>(x, y); }
  static double mul(double x, double y) { return rounding::mul<rounding::F64, rounding::rn>(x, y); }
  static double fma(double x, double y, double z) { return rounding::fma<rounding::F64, rounding::rn>(x, y, z); }
  template <int N> static double poly(double s, double c0, const double (&c)[N]) {
    for (const double k : c) c0 = fma(c0, s, k);
    return c0;
  }
  // rcp.approx.ftz.f64 and rsqrt.approx.ftz.f64, as the GB10's units of the high word give them (the GPU ISA lane's model in ptx_inline.h): the FP32 unit's
  // answer for the first 20 fraction bits, cut to them, with a low word of 0. A subnormal counts as 0.
  template <bool Root> static double high_unit(double x) {
    const uint32_t hi = uint32_t(bits<uint64_t>(x) >> 32), a = hi & 0x7FFFFFFFu, sign = hi & 0x80000000u;
    uint32_t v;
    if (a > 0x7FF00000u) v = 0x7FFFFFFFu;
    else if (a < 0x00100000u) v = sign | 0x7FF00000u;
    else if (Root && sign) v = 0x7FFFFFFFu;
    else if (a == 0x7FF00000u) v = sign;
    else {
      const int e = int(a >> 20) - 1023, odd = Root ? e & 1 : 0;
      const uint32_t norm = ((a & 0xFFFFFu) << 3) | uint32_t(127 + odd) << 23, u = Root ? approx_unit::rsqrt(norm) : approx_unit::rcp(norm);
      const uint32_t w = (u >> 3) + (uint32_t(1023 - 127 - (Root ? (e - odd) / 2 : e)) << 20);
      v = w < 0x100000u || w >= 0x80000000u ? sign : w | sign;
    }
    return bits<double>(uint64_t(v) << 32);
  }
  static double rcp_high(double x) { return high_unit<false>(x); }
  static uint32_t high_word(double x) { return uint32_t(bits<uint64_t>(x) >> 32); }
  static uint32_t low_word(double x) { return uint32_t(bits<uint64_t>(x)); }
  static double from_words(uint32_t lo, uint32_t hi) { return bits<double>(uint64_t(lo) | uint64_t(hi) << 32); }
  static double neg64(double x) { return bits<double>(bits<uint64_t>(x) ^ 0x8000000000000000u); }
  static double bessel_poly(double x, const uint64_t* c, int n) {
    double p = fma(x, bits<double>(c[0]), bits<double>(c[1]));
    for (int i = 2; i < n; ++i) p = fma(p, x, bits<double>(c[i]));
    return p;
  }
  // CUDA 13.5's exp(|x| / 2), including the integer-bit scaling and its two boundary paths.
  static double bessel_exp_half(double t) {
    static const uint64_t c[] = {0x3E5ADE1569CE2BDFu, 0x3E928AF3FCA213EAu, 0x3EC71DEE62401315u, 0x3EFA01997C89EB71u,
                                 0x3F2A01A014761F65u, 0x3F56C16C1852B7AFu, 0x3F81111111122322u, 0x3FA55555555502A1u,
                                 0x3FC5555555555511u, 0x3FE000000000000Bu, 0x3FF0000000000000u, 0x3FF0000000000000u};
    const double q = fma(t, bits<double>(0x3FF71547652B82FEu), bits<double>(0x4338000000000000u));
    const uint32_t n = low_word(q);
    const double integer = add(q, bits<double>(0xC338000000000000u));
    const double r = fma(integer, bits<double>(0xBFE62E42FEFA39EFu), t);
    const double rr = fma(integer, bits<double>(0xBC7ABC9E3B39803Fu), r);
    const double p = bessel_poly(rr, c, 12);
    const uint32_t lo = low_word(p), hi = high_word(p);
    double scaled = from_words(lo, hi + (n << 20));
    const float high = bits<float>(high_word(t) & 0x7FFFFFFFu);
    if (high < bits<float>(0x4086232Bu)) return scaled;
    scaled = t < 0.0 ? 0.0 : add(t, __builtin_inf());
    if (!(high < bits<float>(0x40874800u))) return scaled;
    const uint32_t half = uint32_t(int32_t(n + (n >> 31)) >> 1);
    const double adjusted = from_words(lo, hi + (half << 20));
    const double power = from_words(0, ((n - half) << 20) + 0x3FF00000u);
    return mul(power, adjusted);
  }
  // The asymptotic path shared by I0 and I1: exp(|x|) times a refined root and its polynomial.
  static double bessel_asymptotic(double a, const uint64_t* c) {
    const double scale = bessel_exp_half(mul(a, 0.5)), rcp = rcp_high(a);
    const double e = fma(neg64(a), rcp, 1.0), e2 = fma(e, e, e), q = fma(e2, rcp, rcp);
    const double r0 = high_unit<true>(a), r2 = mul(r0, r0), h = fma(a, neg64(r2), 1.0);
    const double hr = mul(h, r0), u = fma(h, 0.375, 0.5), root = fma(u, hr, r0);
    const double p = bessel_poly(q, c, 18), v = mul(root, p), w = mul(v, scale);
    return mul(scale, w);
  }
  static double bessel_i0(double x) {
    static const uint64_t series[] = {0x37D4D7F592957DA6u, 0x3858C41D50AB516Fu, 0x39095DDA3F2C417Bu, 0x39A367189A01363Eu,
                                      0x3A3E90745678B866u, 0x3AD416D14FA3A4BDu, 0x3B669D021FDE720Eu, 0x3BF5601014E95430u,
                                      0x3C80B313C0325230u, 0x3D0522A42FFEF890u, 0x3D8522A440809476u, 0x3E002E85C07BA843u,
                                      0x3E723456789B9DE8u, 0x3EDC71C71C71B63Cu, 0x3F3C71C71C71C7C2u, 0x3F8FFFFFFFFFFFFBu,
                                      0x3FD0000000000000u, 0x3FF0000000000000u};
    static const uint64_t asymptotic[] = {0x41F2F851FC237B1Du, 0x41FFEFDD4FF37461u, 0xC1FA8A1907F57F70u, 0x41E10B6852851C22u,
                                          0xC1B925FC57CCB350u, 0x41885261A7176974u, 0xC1506BFA24BE44DBu, 0x411003CC0DA58B08u,
                                          0xC0C6E73AA6A2C47Au, 0x40785E17BC10541Au, 0xC0216C6690365068u, 0x3FD934E08086004Cu,
                                          0x3FB6AA7C7D428943u, 0x3FA6EAC2735A091Eu, 0x3F9DEBAA90561E71u, 0x3F9CB94DDFD23F70u,
                                          0x3FA9884533D30179u, 0x3FD9884533D43657u};
    const uint64_t w = bits<uint64_t>(x);
    const double a = bits<double>(w & 0x7FFFFFFFFFFFFFFFu);
    const uint32_t hi = high_word(a);
    if (uint32_t(hi - 0x402619FCu) > 0x0799E603u) {
      const double v = bessel_poly(mul(a, a), series, 18);
      return v == v ? v : bits<double>(bits<uint64_t>(v) | (w & 0x8000000000000000u));
    }
    return bessel_asymptotic(a, asymptotic);
  }
  static double bessel_i1(double x) {
    static const uint64_t series[] = {0x38268D52E367973Fu, 0x38A76B71C28918B0u, 0x3958082FE6606ACBu, 0x39F0EC04908E2753u,
                                      0x3A88D983808A730Du, 0x3B1E21624AF0555Au, 0x3BAF18024073231Eu, 0x3C3AB810D07C53A4u,
                                      0x3CC2C97677FAB629u, 0x3D4522A42918D8A1u, 0x3DC27E4FB8F617FCu, 0x3E3845C8A0ABD799u,
                                      0x3EA6C16C16C369A2u, 0x3F0C71C71C71A4B2u, 0x3F65555555555681u, 0x3FAFFFFFFFFFFFF1u};
    static const uint64_t asymptotic[] = {0x41D8729DA7E5A092u, 0xC20A9923A6810426u, 0x42015D3DB3C5FFE0u, 0xC1E4D2D89A3913C1u,
                                          0x41BDCDFF9B080398u, 0xC18C5F2E01FB2FF9u, 0x4152FCFB5FD54150u, 0xC1126D4CD831FC06u,
                                          0x40CA49ABC2CAD407u, 0xC07BF09A8D0B4BCFu, 0x4023F8F8F6F26890u, 0xBFDD6E31961ECE73u,
                                          0xBFBBBDC121C5123Bu, 0xBFAD76AACF55FC53u, 0xBFA4F1C4FF86494Bu, 0xBFA7EFC0E3C7167Eu,
                                          0xBFC32633E6DECF48u, 0x3FD9884533D43649u};
    const uint64_t w = bits<uint64_t>(x);
    const double a = bits<double>(w & 0x7FFFFFFFFFFFFFFFu);
    const uint32_t hi = high_word(a);
    if (uint32_t(hi - 0x40260000u) > 0x0799FFFFu) {
      const double s = mul(x, x), p = mul(bessel_poly(s, series, 16), s);
      return fma(x, p, mul(x, 0.5));
    }
    const double v = bessel_asymptotic(a, asymptotic);
    return bits<double>((bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu) |
                        (w & 0x8000000000000000u));
  }
  // acosh: log1p of x - 1 + sqrt(x^2 - 1), the root from rsqrt.approx.ftz.f64 refined twice; from x - 1 = 2^52 on, log1p(x - 2) + ln 2.
  static double acosh(double x) {
    const double t = add(x, -1.0), s = fma(x, x, -1.0), r = high_unit<true>(s), h = bits<double>(bits<uint64_t>(r) - (uint64_t(0x100000) << 32));
    const uint32_t th = uint32_t(bits<uint64_t>(t) >> 32);
    const double sq = mul(s, r), q = fma(fma(sq, -sq, s), h, sq), z = fma(fma(r, -q, 1.0), h, h), root = fma(fma(q, -q, s), z, q);
    const bool big = th > 0x432FFFFFu;
    const double l = log1p(add(t, big ? -0x1.0000000000001p+0 : th == 0u ? 0.0 : root));
    return big ? add(l, 0x1.62e42fefa39efp-1) : l;
  }
  // The high word of x plus d, as an integer: a step of 2^d in the exponent.
  static double plus_high(double x, uint32_t d) {
    const uint64_t w = bits<uint64_t>(x);
    return bits<double>(uint64_t(uint32_t(w >> 32) + d) << 32 | (w & 0xFFFFFFFFu));
  }
  // cbrt: an FP32 guess 2^(lg2(m) / 3) by the GB10's units for m = |x| / 2^3k from 1/4 to 4, one step of Halley's in FP64 with the quotient from rcp.approx.ftz.f64
  // refined twice, and 2^k back in the exponent with the sign of x. A subnormal x is scaled by 2^54 first. 0, an infinity and a NaN give x + x.
  static double cbrt(double x) {
    const uint64_t w = bits<uint64_t>(x);
    uint64_t v = w & 0x7FFFFFFFFFFFFFFFu;
    int k0 = 0;
    if (!(v >> 52)) v = bits<uint64_t>(mul(bits<double>(v), 0x1p54)), k0 = -18;
    const float third = 0x1.555556p-2f;
    const int k = int(__builtin_floor(double(rounding::mul<rounding::F32, rounding::rn>(float(int(v >> 52) - 1022), third)) + 0.5));  // never a half: n / 3
    const double m = plus_high(bits<double>(v), uint32_t(k) * 0xFFD00000u);
    const float l = bits<float>(approx_unit::lg2(bits<uint32_t>(rounding::narrow<rounding::rn>(m))));
    const double c = bits<float>(approx_unit::ex2(bits<uint32_t>(rounding::mul<rounding::F32, rounding::rn>(l, third)))), c2 = mul(c, c);
    const double d = fma(plus_high(c2, 0x100000u), c, m), r = high_unit<false>(d), g = fma(-d, r, 1.0), q = fma(fma(g, g, g), r, r);
    const double y = plus_high(fma(c, mul(fma(c2, -c, m), q), c), uint32_t(k + k0) << 20), xx = add(x, x);
    return xx == x || xx != xx ? xx : bits<double>(bits<uint64_t>(y) | (w & 0x8000000000000000u));
  }
  // rcbrt: the guess of cbrt for 1 / cbrt(m), with -1/3, then c + c (1/3 + 2/9 d) d for d = 1 - m c^3 taken with its rounding errors, and 2^-k back in the
  // exponent with the sign of x. 0 gives an infinity and an infinity 0, each with the sign of x; a NaN gives x + x with the sign of x.
  static double rcbrt(double x) {
    const uint64_t w = bits<uint64_t>(x), sign = w & 0x8000000000000000u;
    uint64_t v = w & 0x7FFFFFFFFFFFFFFFu;
    int k0 = 0;
    if (!(v >> 52)) v = bits<uint64_t>(mul(bits<double>(v), 0x1p54)), k0 = 18;
    const int k = int(__builtin_floor(double(rounding::mul<rounding::F32, rounding::rn>(float(int(v >> 52) - 1022), 0x1.555556p-2f)) + 0.5));
    const double m = plus_high(bits<double>(v), uint32_t(k) * 0xFFD00000u);
    const float l = bits<float>(approx_unit::lg2(bits<uint32_t>(rounding::narrow<rounding::rn>(m))));
    const double c = bits<float>(approx_unit::ex2(bits<uint32_t>(rounding::mul<rounding::F32, rounding::rn>(l, -0x1.555556p-2f)))), c2 = mul(c, c), p = mul(m, c);
    const double d = fma(p, -fma(c, c, -c2), fma(c2, -fma(m, c, -p), fma(c2, -p, 1.0)));
    const double y = plus_high(fma(fma(d, 0x1.c71c71c71c71cp-3, 0x1.5555555555555p-2), mul(d, c), c), uint32_t(k0 - k) << 20), xx = add(x, x);
    const uint64_t out = xx == x ? (w ^ 0x7FF0000000000000u) & 0xFFFFFFFF00000000u : bits<uint64_t>(xx != xx ? xx : y);
    return bits<double>((out & 0x7FFFFFFFFFFFFFFFu) | sign);
  }
  // The natural logarithm of a positive w that erfinv's sequence takes: w = 2^e m with an even e and m from 1/2 to 2, then 2 atanh((m - 1) / (m + 1)) by a series,
  // the quotient from rcp.approx.ftz.f64 refined twice and corrected once, and e ln 2 with ln 2 in one part.
  static double log_even(double w) {
    const uint64_t v = bits<uint64_t>(w);
    const uint32_t hi = uint32_t(v >> 32);
    const double e = double(int((hi >> 20) & 2046u) - 1022), m = bits<double>(uint64_t((hi & 0x801FFFFFu) | 0x3FE00000u) << 32 | (v & 0xFFFFFFFFu));
    const double a = add(m, -1.0), b = add(m, 1.0), r = high_unit<false>(b), g = fma(-b, r, 1.0), rr = fma(fma(g, g, g), r, r), q = mul(a, rr);
    const double u = fma(fma(-q, a, fma(q, -2.0, a)), rr, q), s = mul(u, u);
    static const double kLog[9] = {0x1.55cf59cdc5d89p-5, 0x1.efd18cf6ebb9cp-5, 0x1.10682edcb8d1bp-4, 0x1.3b1dd3ac7fc96p-4, 0x1.745cb459b54a6p-4,
                                   0x1.c71c741a0669fp-4, 0x1.249249209112ep-3, 0x1.99999999a06c1p-3, 0x1.5555555555535p-2};
    const double y = fma(mul(s, poly(s, 0x1.5c5c218c775c9p-4, kLog)), u, u);
    return fma(e, 0x1.62e42fefa39efp-1, add(y, y));
  }
  // erfinv: L = log(1 - x^2) as log_even takes it; down to -6.25 a polynomial in -3.125 - L, below that one in sqrt(-L) - 3.25, from sqrt(-L) = 4 on one in
  // sqrt(-L) - 5; each times x. |x| = 1 gives an infinity with the sign of x, a larger |x| the NaN FFF8000000000000 times x, and a NaN x times x.
  // The middle polynomial of erfinv, of degree 22, which erfcinv shares.
  static double erfinv_middle(double z) {
    static const double kMid[22] = {-0x1.8ddf93324d327p-63, 0x1.7b83eef0b7c9fp-60, 0x1.9ba72cd589b91p-57, -0x1.33689090a6b96p-53, 0x1.82e11898132e0p-56, 0x1.de4acfd9e26bap-48,
                                    -0x1.6d33eed66c487p-45, -0x1.6f2167040d8e2p-44, 0x1.72a22c2d77e20p-39, -0x1.c8859c4e5c0afp-37, -0x1.dc583d118a561p-35, 0x1.20f47ccf46b3cp-30,
                                    -0x1.1a9e38dc84d60p-28, -0x1.f36cd6d3d46a9p-26, 0x1.c6b4f5d03b787p-22, -0x1.6e8a5434ae8a2p-20, -0x1.d1d1f7b8736f6p-17, 0x1.879c2a212f024p-13,
                                    -0x1.845769484fca8p-11, -0x1.8b6c33114f909p-8, 0x1.ebd80d9b13e28p-3, 0x1.a755e7c99ae86p+0};
    return poly(z, -0x1.135d2e746e627p-68, kMid);
  }
  static double erfinv(double x) {
    static const double kTail[18] = {0x1.85cbe52878635p-24, -0x1.2777453dd3955p-22, 0x1.395abcd554c6cp-26, 0x1.936388a3790adp-20, -0x1.0d5db812b5083p-18, 0x1.8860cd5d652f6p-19,
                                     0x1.a29a0cacdfb23p-17, -0x1.8cef1f80281f2p-15, 0x1.1e684d0b9188ap-14, 0x1.932cd54c8a222p-16, -0x1.7448a89ef8aa3p-12, 0x1.f3cc55ad40c25p-11,
                                     -0x1.ba924132f38b1p-10, 0x1.468eeca533cf8p-9, -0x1.ebadabb891bbdp-9, 0x1.5ffcfe5b76afcp-8, 0x1.0158a6d641d39p+0, 0x1.8abcc380d5a48p+1};
    static const double kFar[16] = {-0x1.18feec0e38727p-32, 0x1.9e6bf2dda45e3p-30, -0x1.0468fb24e2f5fp-28, 0x1.05ac6a8fba182p-27, -0x1.0102e495fb9c0p-26, 0x1.f4c20e1334af8p-26,
                                    -0x1.22d220fdf9c3ep-24, 0x1.ebc8bb824cb54p-23, -0x1.0a8d40ea372ccp-20, 0x1.2fbd29d093d2bp-18, -0x1.4a3497e1e0facp-16, 0x1.3ebf4eb00938fp-14,
                                    -0x1.c2f36a8fc5d53p-13, -0x1.22ea5df04047cp-13, 0x1.02a30d1fba0dcp+0, 0x1.3664ddd1ad7fbp+2};
    const uint64_t w = bits<uint64_t>(x), a = w & 0x7FFFFFFFFFFFFFFFu;
    double p;
    if (uint32_t(a >> 32) >= 0x3FF00000u) p = a > 0x7FF0000000000000u ? x : a == 0x3FF0000000000000u ? __builtin_inf() : bits<double>(uint64_t(0xFFF8000000000000u));
    else {
      const double l = log_even(fma(x, -x, 1.0));
      if (uint32_t(bits<uint64_t>(l) >> 32) <= 0xC018FFFFu) p = erfinv_middle(sub(-3.125, l));
      else {
        const double s = rounding::sqrt<rounding::F64, rounding::rn>(-l);
        p = int32_t(bits<uint64_t>(s) >> 32) > 0x400FFFFF ? poly(add(s, -5.0), -0x1.dcec3a7785389p-36, kFar) : poly(add(s, -3.25), 0x1.3040f87dbd932p-29, kTail);
      }
    }
    return mul(x, p);
  }
  // exp(-a^2) for a >= 0 as erfc's sequence takes it: s = -a^2 rounded, 2^j e^h with h = s - j ln 2 by a series, 2^j in two factors, times 1 plus the rounding
  // error of s.
  static double exp_minus_square(double a) {
    static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                    0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
    const double s = mul(a, -a), k = fma(s, 0x1.71547652b82fep+0, 0x1.8p+52), n = add(k, -0x1.8p+52);
    const double h = fma(n, -0x1.abc9e3b39803fp-56, fma(n, -0x1.62e42fefa39efp-1, s)), e = poly(h, 0x1.ade1569ce2bdfp-26, kExp);
    const int32_t j = int32_t(uint32_t(bits<uint64_t>(k))), half = (j + int32_t(uint32_t(j) >> 31)) >> 1;
    const double v = mul(bits<double>(uint64_t((uint32_t(j - half) << 20) + 0x3FF00000u) << 32), plus_high(e, uint32_t(half) << 20));
    return fma(v, fma(-a, a, -s), v);
  }
  // erfc: for a = |x|, a polynomial of degree 22 in z = (a - 4) / (a + 4), over 1 + 2a, times exp(-a^2); each quotient from rcp.approx.ftz.f64 refined twice and
  // corrected once. Above 27.25 it is 0; for a negative x, 2 minus it. An infinity gives 0 or 2, a NaN x + x.
  static double erfc(double x) {
    const uint64_t w = bits<uint64_t>(x), wa = w & 0x7FFFFFFFFFFFFFFFu;
    const bool negative = int64_t(w) < 0;
    if (wa >> 32 > 0x7FEFFFFFu) return wa == 0x7FF0000000000000u ? (negative ? 2.0 : 0.0) : add(x, x);
    const double v = wa >> 32 > 0x403B4000u ? 0.0 : mul(exp_minus_square(bits<double>(wa)), erfc_scaled(bits<double>(wa)));
    return negative ? sub(2.0, v) : v;
  }
  // normcdf: erfc(u) / 2 for u = -x / sqrt(2) as a sum h + l in two parts (|x| at most 38.5); below x = -1 erfc(u) is corrected for l by its slope. A NaN keeps its sign, as through the GB10's neg.f64.
  static double normcdf(double x) {
    const double y = bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu ? (bits<double>(bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu) > 38.5 ? bits<double>(bits<uint64_t>(38.5) | (bits<uint64_t>(x) & 0x8000000000000000u)) : x) : x;
    const double h = mul(y, -0x1.6a09e667f3bcdp-1), l = fma(y, 0x1.bdd3413b26456p-55, fma(y, -0x1.6a09e667f3bcdp-1, h != h ? h : -h)), u = add(h, l);
    double e = erfc(u);
    if (uint32_t(bits<uint64_t>(y) >> 32) >= 0xBFF00001u) e = fma(mul(mul(u, -2.0), e), add(sub(h, u), l), e);
    return mul(e, 0.5);
  }
  // exp10: 2^j e^h with j = round(x log2 10) and h = (x - j log10 2) ln 10, log10 2 and ln 10 in two parts; in two factors of 2^j from |x| = 307.65 on, 0 or an
  // infinity from 323.6 on, a NaN x + x.
  static double exp10(double x) {
    static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                    0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
    const double k = fma(x, 0x1.a934f0979a371p+1, 0x1.8p+52), n = add(k, -0x1.8p+52), g = fma(n, 0x1.9dc1da994fd21p-59, fma(n, -0x1.34413509f79ffp-2, x));
    const double e = poly(fma(g, 0x1.26bb1bbb55516p+1, mul(g, -0x1.f48ad494ea3e9p-53)), 0x1.ade1569ce2bdfp-26, kExp);
    const int32_t j = int32_t(uint32_t(bits<uint64_t>(k)));
    const uint32_t hi = uint32_t(bits<uint64_t>(x) >> 32);
    const float hs = bits<float>(hi & 0x7FFFFFFFu);
    double v = plus_high(e, uint32_t(j) << 20);
    if (!(hs < 0x1.e674e2p+1f)) {
      v = x != x ? add(x, x) : int32_t(hi) < 0 ? 0.0 : __builtin_inf();
      if (hs < 0x1.e8737p+1f) {
        const int32_t half = (j + int32_t(uint32_t(j) >> 31)) >> 1;
        v = mul(bits<double>(uint64_t((uint32_t(j - half) << 20) + 0x3FF00000u) << 32), plus_high(e, uint32_t(half) << 20));
      }
    }
    return v;
  }
  // exp(a^2) erfc(a) for a >= 0 as erfc and erfcx take it below 27.25 and 32.
  static double erfc_scaled(double a) {
    static const double kErfc[22] = {-0x1.4e1c6fd03d328p-27, -0x1.330149f7a56b6p-27, 0x1.bedded8376273p-24, 0x1.f9254c3abf22bp-25, -0x1.b9068c2148cf0p-21, 0x1.4c6454db34009p-22,
                                     0x1.7f1c378f2311dp-18, -0x1.78e051c6d5c58p-17, -0x1.995b4ead14a90p-16, 0x1.3be27cf0a29b2p-13, -0x1.a1def3e81672ep-13, -0x1.8d4abe68c1713p-11,
                                     0x1.49c67210dd6b4p-8, -0x1.096238568e357p-6, 0x1.3079edf8c2dc9p-5, -0x1.0fb06dff601fcp-4, 0x1.7fee004dfbcdcp-4, -0x1.9ddb23c3db8c6p-4,
                                     0x1.16ecefcfa5fdap-4, 0x1.f7f5df66fb6d6p-7, -0x1.1df1ad154a29dp-3, 0x1.3ba5916e9fd7fp+0};
    const double b = add(a, 4.0), r = high_unit<false>(b), g = fma(-b, r, 1.0), rr = fma(fma(g, g, g), r, r), q = mul(add(a, -4.0), rr);
    const double z = fma(rr, fma(-q, a, fma(add(q, 1.0), -4.0, a)), q), p = poly(z, -0x1.8774ad4e0bfd7p-32, kErfc);
    const double d = fma(a, 2.0, 1.0), c = high_unit<false>(d), f = fma(-d, c, 1.0), cc = fma(fma(f, f, f), c, c), m = mul(cc, p);
    return fma(sub(fma(a, mul(m, -2.0), p), m), cc, m);
  }
  // erfcx: below |x| = 32 erfc_scaled(|x|), from there on (1/x) / sqrt(pi) times a series in 1/x^2. For a negative x, 2 exp(x^2) (1 plus the rounding error of x^2)
  // minus that; exp(x^2) by the series of exp_minus_square, in two factors of 2^j from x^2 = 708.4 on, and an infinity from 745 on.
  static double erfcx(double x) {
    const uint64_t w = bits<uint64_t>(x);
    double y;
    if ((w >> 32 & 0x7FFFFFFFu) < 0x40400000u) y = erfc_scaled(bits<double>(w & 0x7FFFFFFFFFFFFFFFu));
    else {
      static const double kTail[5] = {0x1.a4p+2, -0x1.ep+0, 0x1.8p-1, -0.5, 1.0};
      const double r = rounding::div<rounding::F64, rounding::rn>(1.0, x);
      y = mul(mul(r, 0x1.20dd750429b6dp-1), poly(mul(r, r), -0x1.d88p+4, kTail));
    }
    if (int32_t(w >> 32) > -1) return y;
    static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                    0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
    const double s = mul(x, x), k = fma(s, 0x1.71547652b82fep+0, 0x1.8p+52), n = add(k, -0x1.8p+52);
    const double e = poly(fma(n, -0x1.abc9e3b39803fp-56, fma(n, -0x1.62e42fefa39efp-1, s)), 0x1.ade1569ce2bdfp-26, kExp);
    const int32_t j = int32_t(uint32_t(bits<uint64_t>(k)));
    const uint32_t hs = uint32_t(bits<uint64_t>(s) >> 32) & 0x7FFFFFFFu;
    double v = plus_high(e, uint32_t(j) << 20);
    if (!(bits<float>(hs) < bits<float>(0x4086232Bu))) {
      v = add(s, __builtin_inf());
      if (bits<float>(hs) < bits<float>(0x40874800u)) {
        const int32_t half = (j + int32_t(uint32_t(j) >> 31)) >> 1;
        v = mul(bits<double>(uint64_t((uint32_t(j - half) << 20) + 0x3FF00000u) << 32), plus_high(e, uint32_t(half) << 20));
      }
    }
    const double d = add(v, v), u = sub(fma(d, fma(x, x, -s), d), y);
    return d == __builtin_inf() ? d : u;
  }
  // rsqrt.approx.f64, as the GPU ISA lane's model in ptx_inline.h gives it: the high-word seed refined once, a subnormal scaled by 2^54 first.
  static double rsqrt_refined(double x) {
    const uint64_t raw = bits<uint64_t>(x), a = raw & 0x7FFFFFFFFFFFFFFFu;
    if (!a) return bits<double>(raw | 0x7FF0000000000000u);
    if (a > 0x7FF0000000000000u) return bits<double>(raw | 0x0008000000000000u);
    if (a != raw) return bits<double>(uint64_t(0xFFF8000000000000u));
    if (a == 0x7FF0000000000000u) return 0.0;
    const bool small = a < 0x0010000000000000u;
    if (small) x = mul(x, 0x1p54);
    const double r = high_unit<true>(x), err = fma(-mul(r, r), x, 1.0), y = fma(fma(err, 0.375, 0.5), mul(r, err), r);
    return small ? mul(y, 0x1p27) : y;
  }
  // erfcinv: from 0.000965 to 1.99903, erfinv's middle polynomial in -3.125 - log_even(x (2 - x)), times 1 - x. Else, with y = x below 1 and 2 - x from it,
  // and t = 1 / sqrt(-log y): from y = 2^-333 on, the root from rsqrt.approx.ftz.f64 refined once and log_even, and a quotient of two polynomials of degree 7;
  // below, the root from rsqrt.approx.f64 and log_full, and a quotient of degree 4; each negated from x = 1 on. A NaN keeps its sign through both negations.
  static double erfcinv(double x) {
    static const double kNear[7] = {0x1.0a0e7333839aap+1, 0x1.8768cf7e57d5cp+1, 0x1.b77e7e28da583p+1, 0x1.34f26a4f99cf9p+0, 0x1.1f674adb019edp-3, 0x1.5ddae9506431dp-8,
                                    0x1.ada49aa32489cp-15};
    static const double kNearOver[7] = {0x1.11ea3a7cf3820p+2, 0x1.1a0e4a4749594p+2, 0x1.d4e977d38c14dp+1, 0x1.37fd567ec0d5fp+0, 0x1.1fb9d7f676033p-3, 0x1.5ddcdf98946e4p-8,
                                        0x1.ada42d79d8dbbp-15};
    static const double kFar[4] = {0x1.a2013964e259cp+0, 0x1.abfe90921be68p-2, 0x1.7e41314de00d4p-6, 0x1.11bd487102e94p-12};
    static const double kFarOver[4] = {0x1.ae8e5956a143fp+0, 0x1.acce85ff7383dp-2, 0x1.7e43b6cac34fep-6, 0x1.11bd08289eb12p-12};
    const double two_minus = sub(2.0, x);
    if (x >= 0x1.fa4d2ad8f904dp-11 && x <= 0x1.ffc0b65aa4e0ep+0) {
      const double p = erfinv_middle(sub(-3.125, log_even(mul(two_minus, x))));
      return fma(p, -x, p);
    }
    const bool upper = int32_t(bits<uint64_t>(x) >> 32) > 0x3FEFFFFF;
    const double y = upper ? two_minus : x;
    double v;
    if (bits<float>(uint32_t(bits<uint64_t>(y) >> 32)) >= bits<float>(0x2B2BFF2Fu)) {
      const double l = log_even(y), t = high_unit<true>(-l), e = fma(l, mul(t, t), 1.0), r = fma(fma(e, 0.375, 0.5), mul(e, t), t);
      v = rounding::div<rounding::F64, rounding::rn>(poly(r, 0x1.be9222591afabp-1, kNear), mul(r, poly(r, add(r, 0x1.1e90ff51c2197p+1), kNearOver)));
    } else {
      const double l = log_full(y), t = l != l ? bits<double>(bits<uint64_t>(l) | 0x0008000000000000u) : rsqrt_refined(-l);  // the GB10 keeps a NaN's sign here
      v = rounding::div<rounding::F64, rounding::rn>(poly(t, 0x1.8e2101c71b0bfp-1, kFar), mul(t, poly(t, add(t, 0x1.59895c30baa54p+0), kFarOver)));
    }
    return upper && v == v ? -v : v;  // and here
  }
  // normcdfinv: erfcinv(x + x) times -sqrt(2) in two parts, plus 0, which makes a -0 a +0.
  static double normcdfinv(double x) {
    const double e = erfcinv(add(x, x));
    return add(fma(e, -0x1.6a09e667f3bccp+0, mul(e, -0x1.21165f626cdd5p-53)), 0.0);
  }
  // asinh: log1p(|x| + x^2 / (1 + sqrt(1 + x^2))) with the sign of x, the root from rsqrt.approx.ftz.f64 and the quotient from rcp.approx.ftz.f64, each refined;
  // from 2^62 on, log1p(|x|) + ln 2.
  static double asinh(double x) {
    const uint64_t w = bits<uint64_t>(x);
    const double a = bits<double>(w & 0x7FFFFFFFFFFFFFFFu), s = fma(x, x, 1.0), r = high_unit<true>(s), e = fma(s, -mul(r, r), 1.0);
    const double d = fma(s, fma(fma(e, 0.375, 0.5), mul(e, r), r), 1.0), c = high_unit<false>(d), f = fma(-d, c, 1.0), q = fma(fma(f, f, f), c, c);
    const bool big = (w >> 32 & 0x7FFFFFFFu) > 0x43DFFFFFu;
    const double l = log1p(big ? a : fma(a, mul(a, q), a)), v = big ? add(l, 0x1.62e42fefa39efp-1) : l;
    return bits<double>((bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu) | (w & 0x8000000000000000u));
  }
  // log1p: near 0 a series of 2 atanh(x / (2 + x)); else the logarithm of 1 + x as 2^e times a number from 0.707 to 1.414, with ln 2 in two parts.
  static double log1p(double x) {
    const float high = bits<float>(uint32_t(bits<uint64_t>(x) >> 32));  // the high word read as an FP32 number, as the sequence asks
    if (high < 0x1.caaaaap+0f && high > -0x1.b33332p+0f) {
      const double q = rounding::div<rounding::F64, rounding::rn>(x, add(x, 2.0)), r = mul(q, -x), u = add(x, r), s = mul(u, u);
      const double p = poly(s, 0x1.372fb2fbe14b5p-20, {0x1.087ffceb2dc44p-18, 0x1.3b9ff890f468cp-16, 0x1.7457efd51baf8p-14, 0x1.c71c8de3ce825p-12,
                                                         0x1.249248fa4661fp-9, 0x1.99999999d70c4p-7, 0x1.5555555555462p-4});
      return add(x, fma(mul(s, p), u, r));
    }
    return log_full(add(x, 1.0));
  }
  // The natural logarithm of y as log1p and erfcinv take it: y as 2^e times a number from 0.707 to 1.414 (a subnormal scaled by 2^54 first), a series of
  // 2 atanh, and ln 2 in two parts. 0 gives -infinity, a negative y or -infinity a NaN, and an infinity or a NaN passes.
  static double log_full(double y) {
    int e = -1023;
    if (int32_t(bits<uint64_t>(y) >> 32) <= 0xFFFFF) y = mul(y, 0x1p54), e = -1077;
    const uint64_t w = bits<uint64_t>(y);
    const uint32_t hi = uint32_t(w >> 32);
    if (hi - 1u > 0x7FEFFFFEu) return hi & 0x7FFFFFFFu ? fma(y, __builtin_inf(), __builtin_inf()) : -__builtin_inf();
    e += int(hi >> 20);
    uint32_t top = (hi & 0xFFFFFu) | 0x3FF00000u;
    if (top >= 0x3FF6A09Fu) top -= 0x100000u, ++e;
    const double m = bits<double>(uint64_t(top) << 32 | (w & 0xFFFFFFFFu)), a = add(m, -1.0), b = add(m, 1.0), r0 = rcp_high(b);
    const double e1 = fma(-b, r0, 1.0), rr = fma(fma(e1, e1, e1), r0, r0), u = fma(a, rr, mul(a, rr)), s = mul(u, u);
    const double p = poly(s, 0x1.1380b3ae80f1ep-20, {0x1.0ee258b7a8b04p-18, 0x1.3b2669f02676fp-16, 0x1.745cba9ab0956p-14, 0x1.c71c72d1b5154p-12,
                                                       0x1.24924923be72dp-9, 0x1.999999999a3c4p-7, 0x1.5555555555554p-4});
    const double d = sub(a, u), z = mul(rr, fma(-u, a, add(d, d))), corr = fma(mul(s, p), u, z), n = double(e);
    const double h = fma(n, 0x1.62e42fefa39efp-1, u), g = sub(fma(n, -0x1.62e42fefa39efp-1, h), u);
    return add(h, fma(n, 0x1.abc9e3b39803fp-56, sub(corr, g)));
  }
  static int ilogb(double x) {
    const uint64_t a = bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu;
    return a == 0u || a > 0x7FF0000000000000u ? -2147483647 - 1 : a == 0x7FF0000000000000u ? 2147483647 : exponent(a);
  }
};
template <class... T> using Doubles = typename std::enable_if<!(std::is_same<T, float>::value && ...), double>::type;  // as in C++: a float among others

}  // namespace device_math
}  // namespace emu

#define CUDA_EMU_MATH_FLOAT(name)                                                                            \
  static inline float cuda_emu_##name##f(float x) { return emu::device_math::Functions::name(x); }           \
  static inline float cuda_emu_##name(float x) { return emu::device_math::Functions::name(x); }
#define CUDA_EMU_MATH_ONE(name)                                                                              \
  CUDA_EMU_MATH_FLOAT(name)                                                                                  \
  template <class T> static inline emu::device_math::Doubles<T> cuda_emu_##name(T x) { return ::name(double(x)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
#define CUDA_EMU_MATH_OWN(name) CUDA_EMU_MATH_FLOAT(name) template <class T> float cuda_emu_##name(T) = delete;
#define CUDA_EMU_MATH_TWO(name)                                                                              \
  static inline float cuda_emu_##name##f(float x, float y) { return emu::device_math::Functions::name(x, y); } \
  static inline float cuda_emu_##name(float x, float y) { return emu::device_math::Functions::name(x, y); }  \
  template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_##name(T x, U y) { return ::name(double(x), double(y)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
CUDA_EMU_MATH_ONE(sin)
CUDA_EMU_MATH_ONE(cos)
CUDA_EMU_MATH_ONE(tan)
CUDA_EMU_MATH_ONE(exp)
namespace emu {
namespace device_math {
namespace fp64 {
namespace hostlibc {
using F = Fp64;
static inline double exp2(double x) {
  static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                  0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
  const double k = F::add(x, 0x1.8p+52), f = F::sub(x, F::add(k, -0x1.8p+52));
  const double e = F::poly(F::fma(f, 0x1.62e42fefa39efp-1, F::mul(f, 0x1.abc9e3b39803fp-56)), 0x1.ade1569ce2bdfp-26, kExp);
  const int32_t j = int32_t(uint32_t(bits<uint64_t>(k)));
  const uint32_t hi = uint32_t(bits<uint64_t>(x) >> 32);
  const float hs = bits<float>(hi & 0x7FFFFFFFu);
  double v = F::plus_high(e, uint32_t(j) << 20);
  if (!(hs < 0x1.1fep+2f)) {
    v = x != x ? F::add(x, x) : int32_t(hi) < 0 ? 0.0 : __builtin_inf();
    if (hs < 0x1.2198p+2f) {
      const int32_t half = (j + int32_t(uint32_t(j) >> 31)) >> 1;
      v = F::mul(bits<double>(uint64_t((uint32_t(j - half) << 20) + 0x3FF00000u) << 32), F::plus_high(e, uint32_t(half) << 20));
    }
  }
  return v;
}
}  // namespace hostlibc
}  // namespace fp64
}  // namespace device_math
}  // namespace emu
CUDA_EMU_MATH_FLOAT(exp2)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_exp2(T x) { return emu::device_math::fp64::hostlibc::exp2(double(x)); }
namespace std { using ::cuda_emu_exp2; using ::cuda_emu_exp2f; }
CUDA_EMU_MATH_ONE(expm1)
CUDA_EMU_MATH_ONE(sinh)
CUDA_EMU_MATH_ONE(cosh)
CUDA_EMU_MATH_ONE(tanh)
CUDA_EMU_MATH_ONE(log)
CUDA_EMU_MATH_ONE(log10)
CUDA_EMU_MATH_ONE(log2)
CUDA_EMU_MATH_FLOAT(log1p)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_log1p(T x) { return emu::device_math::Fp64::log1p(double(x)); }
namespace std { using ::cuda_emu_log1p; using ::cuda_emu_log1pf; }
CUDA_EMU_MATH_FLOAT(logb)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_logb(T x) { return emu::device_math::Fp64::logb(double(x)); }
namespace std { using ::cuda_emu_logb; using ::cuda_emu_logbf; }
CUDA_EMU_MATH_FLOAT(asinh)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_asinh(T x) { return emu::device_math::Fp64::asinh(double(x)); }
namespace std { using ::cuda_emu_asinh; using ::cuda_emu_asinhf; }
CUDA_EMU_MATH_FLOAT(acosh)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_acosh(T x) { return emu::device_math::Fp64::acosh(double(x)); }
namespace std { using ::cuda_emu_acosh; using ::cuda_emu_acoshf; }
CUDA_EMU_MATH_ONE(atanh)
CUDA_EMU_MATH_ONE(asin)
CUDA_EMU_MATH_ONE(acos)
CUDA_EMU_MATH_ONE(atan)
CUDA_EMU_MATH_FLOAT(cbrt)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_cbrt(T x) { return emu::device_math::Fp64::cbrt(double(x)); }
namespace std { using ::cuda_emu_cbrt; using ::cuda_emu_cbrtf; }
CUDA_EMU_MATH_ONE(erf)
CUDA_EMU_MATH_FLOAT(erfc)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_erfc(T x) { return emu::device_math::Fp64::erfc(double(x)); }
namespace std { using ::cuda_emu_erfc; using ::cuda_emu_erfcf; }
CUDA_EMU_MATH_ONE(lgamma)
CUDA_EMU_MATH_ONE(sqrt)
// The whole numbers of an FP64 number, as in CUDA 13.0 and 13.5, on its word: the rounding mode of the host has no part in them, nor has -ftz=true. A result of 0 has the sign of x, and a NaN keeps its
// sign and payload and gets quiet. As an integer, the nearest end of the range past it, and for a NaN the least number.
namespace emu {
namespace device_math {
enum Whole { kCut, kDown, kUp, kEven, kAway };
template <Whole HOW> static inline double whole_fp64(double x) {
  const uint64_t w = bits<uint64_t>(x), a = w & 0x7FFFFFFFFFFFFFFFu, sign = w ^ a, e = a >> 52, half = 0x3FE0000000000000u;
  if (a > 0x7FF0000000000000u) return bits<double>(w | 0x0008000000000000u);
  if (e >= 1075u) return x;
  if (e < 1023u) {
    const bool up = HOW == kDown ? sign && a : HOW == kUp ? !sign && a : HOW == kEven ? a > half : HOW == kAway && a >= half;
    return bits<double>(sign | (up ? 0x3FF0000000000000u : 0u));
  }
  const uint64_t one = uint64_t(1) << (1075u - e), rest = w & (one - 1u), tie = one >> 1;
  const bool up = HOW == kDown ? sign && rest : HOW == kUp ? !sign && rest : HOW == kEven ? rest > tie || (rest == tie && (w & one)) : HOW == kAway && rest >= tie;
  return bits<double>(w - rest + (up ? one : 0u));  // a carry goes to the exponent
}
template <Whole HOW> static inline int64_t int64_fp64(double x) {
  const double v = whole_fp64<HOW>(x);
  return v >= 0x1p63 ? 9223372036854775807ll : v >= -0x1p63 ? int64_t(v) : -9223372036854775807ll - 1;
}
namespace fp64 {
using ::ilogb;
static inline long lround(double x) { return int64_fp64<kAway>(x); }
static inline long long llround(double x) { return int64_fp64<kAway>(x); }
static inline long lrint(double x) { return int64_fp64<kEven>(x); }
static inline long long llrint(double x) { return int64_fp64<kEven>(x); }
// sinpi: n the nearest whole number to 2x, a = pi (x - n/2) in two parts, and the series of sin or, for an odd n, cos of the CUDA runtime's table, with the sign
// of n / 2 in its second bit; a whole x, an infinity among them, gives x * 0. The high word of 2x is that of x plus 2^20, so an infinity wraps to -0.
static inline double sinpi_core(double x) {
  static const double kSin[6] = {-0x1.ae5f12cb0d246p-26, 0x1.71de369ace392p-19, -0x1.a01a019db62a1p-13, 0x1.1111111110818p-7, -0x1.5555555555554p-3, 0.0};
  static const double kCos[6] = {0x1.1eea7c1ef8528p-29, -0x1.27e4f8e06e6d9p-22, 0x1.a01a019ddbce9p-16, -0x1.6c16c16c15d47p-10, 0x1.5555555555551p-5, -0.5};
  const double n = whole_fp64<kEven>(Fp64::plus_high(x, 0x100000u)), t = Fp64::fma(n, -0.5, x);
  const int64_t i = n != n ? 0 : int64_fp64<kCut>(n);
  const double a = Fp64::fma(t, 0x1.921fb54442d18p+1, Fp64::mul(t, 0x1.1a62633145c07p-53)), s = Fp64::mul(a, a);
  const bool odd = i & 1;
  double p = odd ? -0x1.8ff8320fd8164p-37 : 0x1.5db65f9785ebap-33;
  for (const double c : odd ? kCos : kSin) p = Fp64::fma(p, s, c);
  const double v = odd ? Fp64::fma(p, s, 1.0) : Fp64::fma(p, a, a);
  return i & 2 ? Fp64::sub(0.0, v) : v;
}
static inline double sinpi(double x) {
  const double w = sinpi_core(x);
  return x == whole_fp64<kCut>(x) ? Fp64::mul(x, 0.0) : w;
}
// The steps of tgamma's sequence, each as the GB10 rounds it, with the operands in the sequence's order, which decides the NaN that passes.
namespace gamma {
using F = Fp64;
static inline double hi_word(double x, uint32_t h) { return bits<double>(uint64_t(h) << 32 | (bits<uint64_t>(x) & 0xFFFFFFFFu)); }
// log x as a sum hi + lo: x = 2^n m with m from 0.707 to 1.414 (a subnormal scaled by 2^54 first), u = 2 (m - 1) / (m + 1) with its low part, and
// log m = u + u^3 c(u^2) in double-double arithmetic, plus n ln 2 with ln 2 in two parts.
static inline double log_dd(double x, double& lo) {
  static const double kLog[6] = {0x1.0f5d241ad3b5ap-18, 0x1.3b20a75488a3fp-16, 0x1.745cde4faecd5p-14, 0x1.c71c7258a578bp-12, 0x1.249249242b910p-9, 0x1.9999999999dfbp-7};
  uint32_t hi = uint32_t(bits<uint64_t>(x) >> 32);
  int e = int(hi >> 20);
  if (!e) x = F::mul(x, 0x1p54), hi = uint32_t(bits<uint64_t>(x) >> 32), e = int(hi >> 20) - 54;
  int n = e - 1023;
  uint32_t top = (hi & 0x800FFFFFu) | 0x3FF00000u;
  if (top >= 0x3FF6A09Fu) top -= 0x100000u, n = e - 1022;
  const double m = hi_word(x, top), a = F::add(m, -1.0), b = F::add(m, 1.0), r0 = F::high_unit<false>(b), g = F::fma(-b, r0, 1.0);
  const double rr = F::fma(F::fma(g, g, g), r0, r0), u = F::fma(a, rr, F::mul(a, rr)), s = F::mul(u, u), p = F::poly(s, 0x1.0f5ff7d2cafe2p-20, kLog);
  const double d28 = F::sub(a, u), ul = F::mul(rr, F::fma(-u, a, F::add(d28, d28)));
  const double c33 = F::fma(s, p, 0x1.5555555555555p-4), c37 = F::add(F::fma(s, p, F::sub(0x1.5555555555555p-4, c33)), -0x1.6a4cb00b9e7b0p-59);
  const double ch = F::add(c33, c37), cl = F::add(c37, F::sub(c33, ch));
  const double u2 = F::mul(u, u), u2l = F::fma(u, F::plus_high(ul, 0x100000u), F::fma(u, u, -u2));
  const double u3 = F::mul(u2, u), u3l = F::fma(u2l, u, F::fma(u2, ul, F::fma(u2, u, -u3)));
  const double t = F::mul(ch, u3), tl = F::fma(cl, u3, F::fma(ch, u3l, F::fma(ch, u3, -t))), t56 = F::add(t, tl), t58 = F::add(tl, F::sub(t, t56));
  const double v59 = F::add(u, t56), v63 = F::add(ul, F::add(t58, F::add(t56, F::sub(u, v59)))), h64 = F::add(v59, v63), l66 = F::add(v63, F::sub(v59, h64));
  const double nd = double(n), h70 = F::fma(nd, 0x1.62e42fefa39efp-1, h64);
  const double l74 = F::fma(nd, 0x1.abc9e3b39803fp-56, F::sub(l66, F::sub(F::fma(nd, -0x1.62e42fefa39efp-1, h70), h64))), h75 = F::add(h70, l74);
  lo = F::add(l74, F::sub(h70, h75));
  return h75;
}
// e^d as erfcx's exp(x^2) takes it: 2^j e^h by a series, in two factors of 2^j from |d| = 708.4 on, 0 or an infinity from 745 on.
static inline double exp_core(double d) {
  static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                  0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
  const double k = F::fma(d, 0x1.71547652b82fep+0, 0x1.8p+52), n = F::add(k, -0x1.8p+52);
  const double e = F::poly(F::fma(n, -0x1.abc9e3b39803fp-56, F::fma(n, -0x1.62e42fefa39efp-1, d)), 0x1.ade1569ce2bdfp-26, kExp);
  const int32_t j = int32_t(uint32_t(bits<uint64_t>(k)));
  const float hs = bits<float>(uint32_t(bits<uint64_t>(d) >> 32) & 0x7FFFFFFFu);
  double v = F::plus_high(e, uint32_t(j) << 20);
  if (!(hs < 0x1.0c4656p+2f)) {
    v = d < 0.0 ? 0.0 : F::add(d, __builtin_inf());
    if (hs < 0x1.0e9p+2f) {
      const int32_t half = (j + int32_t(uint32_t(j) >> 31)) >> 1;
      v = F::mul(bits<double>(uint64_t((uint32_t(j - half) << 20) + 0x3FF00000u) << 32), F::plus_high(e, uint32_t(half) << 20));
    }
  }
  return v;
}
// x^y for the x > 0 of tgamma: e^(y log x) in double-double arithmetic; a y of 2^1016 or more loses bits of its exponent first.
static inline double pow_dd(double x, double y) {
  double ll;
  const double lh = log_dd(x, ll);
  const uint32_t hy = uint32_t(bits<uint64_t>(y) >> 32), yh = hy << 1 > 0xFDFFFFFFu ? hy & 0xFF0FFFFFu : hy;
  const double yy = hi_word(y, yh), p = F::mul(lh, yy), pl = F::fma(ll, yy, F::fma(lh, yy, -p)), d1 = F::add(p, pl), d2 = F::add(pl, F::sub(p, d1));
  const double v = exp_core(d1);
  return bits<double>(bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu) == __builtin_inf() ? v : F::fma(v, d2, v);
}
// 1 + the series of Stirling's formula in 1/a, times f, with 1/a from rcp.approx.ftz.f64 refined twice.
static inline double stirling(double a, double f) {
  static const double kSt[12] = {0x1.3c25da81303d5p-8, -0x1.b7c37a96cfc72p-9, 0x1.5a85abde1e324p-12, 0x1.a8b28f07b3f05p-11, -0x1.a15d1d45a282fp-15, -0x1.367d3468cb5bep-11,
                                 0x1.2471b0e9f1005p-14, 0x1.9b1004744d5c4p-11, -0x1.e13ce69ab4b7fp-13, -0x1.5f7268ecf8a01p-9, 0x1.c71c71c71ace0p-9, 0x1.5555555555556p-4};
  const double r = F::high_unit<false>(a), g = F::fma(-a, r, 1.0), ri = F::fma(F::fma(g, g, g), r, r);
  return F::fma(F::mul(ri, F::poly(ri, -0x1.4bee47c38a637p-9, kSt)), f, f);
}
static const double kSmall[15] = {-0x1.af7049ae8a594p-23, 0x1.301d46d4b22f5p-20, -0x1.50272aeed0fc4p-20, -0x1.51ce1a40516f8p-16, 0x1.0c8aa7419084cp-13, -0x1.c3650196bad8ap-13,
                                  -0x1.31711365a3e26p-10, 0x1.d919c52a7df35p-8, -0x1.3b4af28386f4dp-7, -0x1.59af103c37b4dp-5, 0x1.5512320b439efp-3, -0x1.5815e8fa26f4fp-5,
                                  -0x1.4fcf4026afa2bp-1, 0x1.2788cfc6fb619p-1, 1.0};
}  // namespace gamma
// tgamma: for 0 <= x < 4 (the high word read as FP32 picks the steps), the factors x - 1, x - 2, x - 3 down to [0.5, 1.5) and 1 / Gamma there by a polynomial
// of degree 15; up to 171.6 Stirling's formula, e^((x - 1/2) log x - x) sqrt(2 pi) in double-double arithmetic, then an infinity. Below 0: NaN for a whole x,
// for -4 < x < 0 the factors up and the polynomial, down to -185 the reflection pi / (sin(pi x) x Gamma(-x)) with x^(x - 1/2) by a pow in double-double
// arithmetic, in two factors from -143.125 on, and below a zero with the sign of Gamma. A NaN gives x + x.
static inline double tgamma(double x) {
  using F = Fp64;
  using gamma::kSmall;
  const float hf = bits<float>(uint32_t(bits<uint64_t>(x) >> 32));
  if (x >= 0.0) {
    if (hf < 0x1.2p+1f) {
      const bool p10 = hf >= 0x1.18p+1f, p11 = hf >= 0x1.08p+1f, p12 = hf >= 0x1.fp+0f, p13 = hf >= 0x1.cp+0f;
      const double d132 = F::add(x, -1.0), d133 = p10 ? d132 : 1.0, d134 = p10 ? d132 : x;
      const double d138 = p11 ? F::fma(d134, d133, -d133) : 1.0, d139 = p11 ? F::add(d134, -1.0) : x;
      const double d143 = p12 ? F::fma(d139, d138, -d138) : 1.0, d144 = p12 ? F::add(d139, -1.0) : x;
      const double p = F::poly(p13 ? F::add(d144, -1.0) : x, 0x1.81b4960fcf5c9p-28, kSmall);
      return rounding::div<rounding::F64, rounding::rn>(d143, p13 ? p : F::mul(x, p));
    }
    double ll;
    const double lh = gamma::log_dd(x, ll), h = F::add(x, -0.5), d79 = F::mul(lh, h), d82 = F::fma(ll, h, F::fma(lh, h, -d79)), d83 = F::add(d79, d82);
    const double d85 = F::add(d82, F::sub(d79, d83)), d86 = F::sub(d83, x), d89 = F::add(d85, F::sub(F::sub(d83, d86), x)), d2 = F::add(d86, d89);
    const double d3 = F::add(d89, F::sub(d86, d2)), v = gamma::exp_core(d2), d110 = F::fma(d3, v, v);
    const double y = gamma::stirling(x, F::fma(d110, 0x1.40d931ff62706p+1, F::mul(d110, -0x1.a6a0d6f814637p-53)));
    return x >= 0x1.573fae561f648p+7 ? __builtin_inf() : y;
  }
  if (!(x < 0.0)) return F::add(x, x);
  if (x == whole_fp64<kCut>(x)) return bits<double>(uint64_t(0xFFF8000000000000u));
  if (!(hf <= -0x1.2p+1f)) {
    const bool p24 = hf <= -0x1.18p+1f, p25 = hf <= -0x1.08p+1f, p26 = hf <= -0x1.fp+0f, p27 = hf <= -0x1.cp+0f;
    const double d250 = p24 ? F::fma(x, x, x) : x, d251 = p24 ? F::add(x, 1.0) : x;
    const double d254 = p25 ? F::fma(d251, d250, d250) : x, d255 = p25 ? F::add(d251, 1.0) : x;
    const double d258 = p26 ? F::fma(d255, d254, d254) : x, d259 = p26 ? F::add(d255, 1.0) : x;
    const double d262 = p27 ? F::fma(d259, d258, d258) : x, d263 = p27 ? F::add(d259, 1.0) : x;
    return rounding::div<rounding::F64, rounding::rn>(1.0, F::mul(d262, F::poly(d263, 0x1.81b4960fcf5c9p-28, kSmall)));
  }
  if (!(hf > -0x1.ce4p+1f)) {
    const double f = whole_fp64<kDown>(x), h = whole_fp64<kDown>(F::mul(f, 0.5));
    return F::sub(f, F::add(h, h)) == 1.0 ? -0.0 : 0.0;
  }
  static const double kExp[11] = {0x1.28af3fca213eap-22, 0x1.71dee62401315p-19, 0x1.a01997c89eb71p-16, 0x1.a01a014761f65p-13, 0x1.6c16c1852b7afp-10, 0x1.1111111122322p-7,
                                  0x1.55555555502a1p-5, 0x1.5555555555511p-3, 0x1.000000000000bp-1, 1.0, 1.0};
  const double a = bits<double>(bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu), d5 = gamma::stirling(a, sinpi_core(x));
  const double k = F::fma(a, 0x1.71547652b82fep+0, 0x1.8p+52), n = F::add(k, -0x1.8p+52);
  double e = F::poly(F::fma(n, -0x1.abc9e3b39803fp-56, F::fma(n, -0x1.62e42fefa39efp-1, a)), 0x1.ade1569ce2bdfp-26, kExp);
  const int32_t j = int32_t(uint32_t(bits<uint64_t>(k)));
  uint32_t scale = (uint32_t(j) << 20) + 0x3FF00000u;
  if (uint32_t(j + 1022) > 2044u) {
    const uint32_t r41 = uint32_t(j + 2046), r43 = (r41 << 19) & 0xFFF00000u;
    scale = (r41 << 20) - r43, e = F::mul(bits<double>(uint64_t(r43) << 32), e);
  }
  const double d236 = F::mul(e, bits<double>(uint64_t(scale) << 32)), d238 = F::fma(d236, 0x1.40d931ff62706p+0, F::mul(d236, -0x1.a6a0d6f814637p-54));
  const double d240 = rounding::div<rounding::F64, rounding::rn>(d238, F::mul(a, d5)), d241 = F::add(a, -0.5);
  const double pw = gamma::pow_dd(a, -(hf > -0x1.c3c8p+1f || hf != hf ? d241 : F::plus_high(d241, 0xFFF00000u)));
  return F::mul(pw, hf <= -0x1.c3c8p+1f ? F::mul(pw, d240) : d240);
}
// The two series of sinpi_core for a = pi t and s = a^2: sin and cos, from the CUDA runtime's table.
static inline double sin_series(double a, double s) {
  static const double kS[6] = {-0x1.ae5f12cb0d246p-26, 0x1.71de369ace392p-19, -0x1.a01a019db62a1p-13, 0x1.1111111110818p-7, -0x1.5555555555554p-3, 0.0};
  return Fp64::fma(Fp64::poly(s, 0x1.5db65f9785ebap-33, kS), a, a);
}
static inline double cos_series(double s) {
  static const double kC[6] = {0x1.1eea7c1ef8528p-29, -0x1.27e4f8e06e6d9p-22, 0x1.a01a019ddbce9p-16, -0x1.6c16c16c15d47p-10, 0x1.5555555555551p-5, -0.5};
  return Fp64::fma(Fp64::poly(s, -0x1.8ff8320fd8164p-37, kC), s, 1.0);
}
// The start of cospi and sincospi: from |x| = 2^53 on (a whole number), x * 0; then n, the nearest whole number to 2x, and t = x - n/2.
static inline double quarter(double& x, int64_t& i) {
  if ((uint32_t(bits<uint64_t>(x) >> 32) << 1) > 0x86800000u) x = Fp64::mul(x, 0.0);
  const double n = whole_fp64<kEven>(Fp64::plus_high(x, 0x100000u)), d = Fp64::fma(n, -0.5, x);
  i = n != n ? 0 : int64_fp64<kCut>(n);
  return Fp64::fma(d, 0x1.921fb54442d18p+1, Fp64::mul(d, 0x1.1a62633145c07p-53));
}
// cospi: the series of sinpi a quarter on, n + 1 in place of n, so cos for an even n and sin for an odd one, negated by the second bit of n + 1.
static inline double cospi(double x) {
  int64_t i;
  const double a = quarter(x, i), s = Fp64::mul(a, a);
  const double v = i & 1 ? sin_series(a, s) : cos_series(s);
  return (uint32_t(i) + 1u) & 2u ? Fp64::sub(0.0, v) : v;
}
// sincospi: both series; for an odd n they swap, the cosine negated, and both are negated by the second bit of n, as sign flips. The cosine gets + 0, the sine
// of a whole x is x * 0.
static inline void sincospi(double x, double* sp, double* cp) {
  int64_t i;
  const double a = quarter(x, i), s = Fp64::mul(a, a), c = cos_series(s), si = sin_series(a, s);
  const uint64_t flip = i & 2 ? 0x8000000000000000u : 0u;
  const double sv = bits<double>(bits<uint64_t>(i & 1 ? c : si) ^ flip), cv = bits<double>(bits<uint64_t>(i & 1 ? bits<double>(bits<uint64_t>(si) ^ 0x8000000000000000u) : c) ^ flip);
  *cp = Fp64::add(cv, 0.0);
  *sp = x == whole_fp64<kCut>(x) ? Fp64::mul(x, 0.0) : sv;
}
}  // namespace fp64
}  // namespace device_math
}  // namespace emu
// Double exp uses the same FP64 sequence as the internal gamma implementation.
template <> inline double cuda_emu_exp(double x) { return emu::device_math::fp64::gamma::exp_core(double(x)); }
#define CUDA_EMU_MATH_ROUND(name, how)                                                                       \
  CUDA_EMU_MATH_FLOAT(name)                                                                                  \
  template <class T> static inline emu::device_math::Doubles<T> cuda_emu_##name(T x) { return emu::device_math::whole_fp64<emu::device_math::how>(double(x)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
CUDA_EMU_MATH_ROUND(floor, kDown)
CUDA_EMU_MATH_ROUND(ceil, kUp)
CUDA_EMU_MATH_ROUND(trunc, kCut)
CUDA_EMU_MATH_ROUND(rint, kEven)
CUDA_EMU_MATH_ROUND(nearbyint, kEven)
CUDA_EMU_MATH_ROUND(round, kAway)
#undef CUDA_EMU_MATH_ROUND
CUDA_EMU_MATH_FLOAT(exp10)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_exp10(T x) { return emu::device_math::Fp64::exp10(double(x)); }
namespace std { using ::cuda_emu_exp10; using ::cuda_emu_exp10f; }
CUDA_EMU_MATH_FLOAT(sinpi)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_sinpi(T x) { return emu::device_math::fp64::sinpi(double(x)); }
namespace std { using ::cuda_emu_sinpi; using ::cuda_emu_sinpif; }
CUDA_EMU_MATH_FLOAT(cospi)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_cospi(T x) { return emu::device_math::fp64::cospi(double(x)); }
namespace std { using ::cuda_emu_cospi; using ::cuda_emu_cospif; }
CUDA_EMU_MATH_FLOAT(tgamma)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_tgamma(T x) { return emu::device_math::fp64::tgamma(double(x)); }
namespace std { using ::cuda_emu_tgamma; using ::cuda_emu_tgammaf; }
CUDA_EMU_MATH_FLOAT(rsqrt)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_rsqrt(T x) { return emu::device_math::Fp64::rsqrt_refined(double(x)); }
namespace std { using ::cuda_emu_rsqrt; using ::cuda_emu_rsqrtf; }
CUDA_EMU_MATH_FLOAT(rcbrt)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_rcbrt(T x) { return emu::device_math::Fp64::rcbrt(double(x)); }
namespace std { using ::cuda_emu_rcbrt; using ::cuda_emu_rcbrtf; }
CUDA_EMU_MATH_FLOAT(erfcx)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_erfcx(T x) { return emu::device_math::Fp64::erfcx(double(x)); }
namespace std { using ::cuda_emu_erfcx; using ::cuda_emu_erfcxf; }
CUDA_EMU_MATH_FLOAT(normcdf)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_normcdf(T x) { return emu::device_math::Fp64::normcdf(double(x)); }
namespace std { using ::cuda_emu_normcdf; using ::cuda_emu_normcdff; }
CUDA_EMU_MATH_FLOAT(erfinv)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_erfinv(T x) { return emu::device_math::Fp64::erfinv(double(x)); }
namespace std { using ::cuda_emu_erfinv; using ::cuda_emu_erfinvf; }
CUDA_EMU_MATH_FLOAT(erfcinv)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_erfcinv(T x) { return emu::device_math::Fp64::erfcinv(double(x)); }
namespace std { using ::cuda_emu_erfcinv; using ::cuda_emu_erfcinvf; }
CUDA_EMU_MATH_FLOAT(normcdfinv)
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_normcdfinv(T x) { return emu::device_math::Fp64::normcdfinv(double(x)); }
namespace std { using ::cuda_emu_normcdfinv; using ::cuda_emu_normcdfinvf; }
CUDA_EMU_MATH_TWO(pow)
CUDA_EMU_MATH_TWO(atan2)
// fmod, remainder and remquo of FP64 numbers, exact as in CUDA 13.0 and 13.5, by long division of their significands. -ftz=true has no part in them. Of the quotient a GB10 gives the last three bits
// with its sign. One NaN comes out quiet with its sign and payload, of two the second, and x of infinity or y of 0 gives fff8000000000000, all with the quotient 0.
namespace emu {
namespace device_math {
struct DivideFp64 {
  static constexpr uint64_t kSign = 0x8000000000000000u, kInfinity = 0x7FF0000000000000u, kQuiet = 0x0008000000000000u;
  double rest;             // of the magnitudes, below that of y
  uint64_t quotient = 0u;  // rounded down, its last bits
  bool special = true;     // rest is the result
  DivideFp64(double x, double y) {
    const uint64_t w = bits<uint64_t>(x), v = bits<uint64_t>(y), a = w & ~kSign, b = v & ~kSign;
    if (a > kInfinity || b > kInfinity) { rest = bits<double>((b > kInfinity ? v : w) | kQuiet); return; }
    if (a == kInfinity || b == 0u) { rest = bits<double>(kSign | kInfinity | kQuiet); return; }
    if (b == kInfinity) { rest = x; return; }
    special = false;
    rest = bits<double>(a);
    if (a < b) return;
    int e, far;
    const uint64_t by = significand(b, e);
    uint64_t left = significand(a, far);
    for (far -= e;; left <<= 1, --far) {
      quotient = quotient << 1 | uint64_t(left >= by);
      if (left >= by) left -= by;
      if (far == 0) break;
    }
    if (left == 0u) { rest = 0.0; return; }
    const int up = __builtin_clzll(left) - 11;
    left <<= up, e -= up;
    rest = bits<double>(e > 0 ? (uint64_t(e - 1) << 52) + left : left >> (1 - e));
  }
  // With its leading one in bit 52, for a subnormal number too, and its exponent, which is then below 1
  static uint64_t significand(uint64_t a, int& e) {
    const int up = a >> 52 ? 0 : __builtin_clzll(a) - 11;
    e = up ? 1 - up : int(a >> 52);
    return up ? a << up : (a & 0x000FFFFFFFFFFFFFu) | 0x0010000000000000u;
  }
};
static inline double fmod_fp64(double x, double y) {
  const DivideFp64 d(x, y);
  return d.special ? d.rest : bits<double>(bits<uint64_t>(d.rest) | (bits<uint64_t>(x) & DivideFp64::kSign));
}
static inline double remquo_fp64(double x, double y, int* quo) {
  const DivideFp64 d(x, y);
  *quo = 0;
  if (d.special) return d.rest;
  const uint64_t sign = bits<uint64_t>(x) & DivideFp64::kSign;
  const double by = bits<double>(bits<uint64_t>(y) & ~DivideFp64::kSign), twice = d.rest + d.rest;
  const bool up = twice > by || (twice == by && (d.quotient & 1u));  // to the nearest quotient, a half to the even one
  const int last = int((d.quotient + uint64_t(up)) & 7u);
  *quo = sign != (bits<uint64_t>(y) & DivideFp64::kSign) ? -last : last;
  return bits<double>(bits<uint64_t>(up ? d.rest - by : d.rest) ^ sign);
}
static inline double remainder_fp64(double x, double y) { int quo; return remquo_fp64(x, y, &quo); }
}  // namespace device_math
}  // namespace emu
#define CUDA_EMU_MATH_TWO_OWN(name)                                                                          \
  static inline float cuda_emu_##name##f(float x, float y) { return emu::device_math::Functions::name(x, y); } \
  static inline float cuda_emu_##name(float x, float y) { return emu::device_math::Functions::name(x, y); }  \
  template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_##name(T x, U y) { return emu::device_math::name##_fp64(double(x), double(y)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
CUDA_EMU_MATH_TWO_OWN(fmod)
CUDA_EMU_MATH_TWO_OWN(remainder)
#undef CUDA_EMU_MATH_TWO_OWN
// hypot of FP64 numbers, as in CUDA 13.0 and 13.5: both are scaled by a power of four from the larger one's exponent, so no square leaves the range, and the root of the sum starts from
// rsqrt.approx.ftz.f64. The answers are a GB10's, up to 2 places from the exact ones. -ftz=true has no part in them.
namespace emu {
namespace device_math {
static inline double fma_fp64(double a, double b, double c) { return rounding::fma<rounding::F64, rounding::rn>(a, b, c); }
// rsqrt.approx.ftz.f64 of a positive normal number: the FP32 unit on the upper word, without its last three bits. The lower word has no part in it and is 0 in the result.
static inline double inverse_root_near_fp64(double x) {
  const uint32_t w = uint32_t(bits<uint64_t>(x) >> 32);
  const int e = int(w >> 20) - 1023, odd = e & 1;
  const uint32_t v = approx_unit::inverse_root((w & 0xFFFFFu) << 3 | uint32_t(127 + odd) << 23);
  return bits<double>(uint64_t((v >> 3) + (uint32_t(1023 - 127 - (e - odd) / 2) << 20)) << 32);
}
// abs.f64: a NaN gets quiet and keeps its sign
static inline uint64_t magnitude_fp64(double x) { return x != x ? bits<uint64_t>(x) | 0x0008000000000000u : bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu; }
static inline double hypot_fp64(double x, double y) {
  const uint64_t a = magnitude_fp64(x), b = magnitude_fp64(y), low = a < b ? a : b, high = a < b ? b : a, infinity = 0x7FF0000000000000u;
  if (low >= infinity) return bits<double>(low);  // infinity before a NaN, and of two NaNs the lower word
  if (low == 0u || high >= infinity) return bits<double>(high);
  const uint64_t step = high & 0xFFC0000000000000u;
  const double down = bits<double>(step ^ 0x7FD0000000000000u), p = down * bits<double>(low), q = down * bits<double>(high), sum = fma_fp64(q, q, p * p);
  const double r = inverse_root_near_fp64(sum), rest = fma_fp64(sum, -(r * r), 1.0), root = sum * fma_fp64(fma_fp64(rest, 0.375, 0.5), rest * r, r);
  return bits<double>(step | 0x0010000000000000u) * root;
}
}  // namespace device_math
}  // namespace emu
static inline float cuda_emu_hypotf(float x, float y) { return emu::device_math::Functions::hypot(x, y); }
static inline float cuda_emu_hypot(float x, float y) { return cuda_emu_hypotf(x, y); }
template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_hypot(T x, U y) { return emu::device_math::hypot_fp64(double(x), double(y)); }
namespace std { using ::cuda_emu_hypot; using ::cuda_emu_hypotf; }
// fdim, copysign, nextafter, fmax and fmin of FP64 numbers, as in CUDA 13.0 and 13.5. -ftz=true has no part in them. For fmax and fmin a NaN of any kind gives the other number, and -0 lies below 0.
// Else a NaN comes out quiet with its sign and payload, and of two NaNs the second. copysign changes the sign bit alone.
namespace emu {
namespace device_math {
static inline double one_nan_fp64(double x, double y) { return bits<double>(bits<uint64_t>(y != y ? y : x) | 0x0008000000000000u); }
static inline double fdim_fp64(double x, double y) { return x != x || y != y ? one_nan_fp64(x, y) : x <= y ? 0.0 : x - y; }
static inline double copysign_fp64(double x, double y) {
  return bits<double>((bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu) | (bits<uint64_t>(y) & 0x8000000000000000u));
}
static inline double nextafter_fp64(double x, double y) {
  if (x != x || y != y) return one_nan_fp64(x, y);
  if (x == y) return y;  // of two zeros the second
  if (x == 0.0) return copysign_fp64(bits<double>(uint64_t(1)), y);
  return bits<double>(bits<uint64_t>(x) + ((x < y) == (x > 0.0) ? uint64_t(1) : ~uint64_t(0)));
}
static inline double fmax_fp64(double x, double y) {
  if (x != x) return y != y ? one_nan_fp64(x, y) : y;
  return y != y || x > y || (x == y && !(bits<uint64_t>(x) >> 63)) ? x : y;
}
static inline double fmin_fp64(double x, double y) {
  if (x != x) return y != y ? one_nan_fp64(x, y) : y;
  return y != y || x < y || (x == y && bits<uint64_t>(x) >> 63) ? x : y;
}
// norm3d, norm4d and their reciprocals of FP64 numbers, as in CUDA 13.0 and 13.5: of the |v| their sum, their largest m by a chain of max (fmax_fp64) and the
// others by min, each scaled by about 1 / m (a power of 2 from m's high word), the sum of squares in fmas from the last min on, and its root from
// rsqrt.approx.ftz.f64 refined once. norm gives the sum where it is not above m (a 0 or an infinity), and m from an infinity or a NaN on; rnorm gives an
// infinity for a sum of 0 and 0 for an infinite m. abs.f64 leaves a NaN as it is, sign and all, as on the GB10.
template <int N> static inline double norm_fp64(const double (&v)[N], bool reciprocal) {
  using F = Fp64;
  double a[N], sum = 0.0;
  for (int k = 0; k < N; ++k) a[k] = v[k] != v[k] ? v[k] : bits<double>(bits<uint64_t>(v[k]) & 0x7FFFFFFFFFFFFFFFu);  // abs.f64 leaves a NaN
  // The GB10 keeps the first of two NaNs in these sums.
  const auto add = [](double x, double y) { return x != x ? bits<double>(bits<uint64_t>(x) | 0x0008000000000000u) : Fp64::add(x, y); };
  sum = add(a[0], a[1]);
  for (int k = 2; k < N; ++k) sum = add(sum, a[k]);
  double low[N - 1], m = fmax_fp64(a[0], a[1]);
  low[0] = fmin_fp64(a[0], a[1]);
  for (int k = 2; k < N; ++k) low[k - 1] = fmin_fp64(m, a[k]), m = fmax_fp64(m, a[k]);
  const uint32_t top = uint32_t(bits<uint64_t>(m) >> 32) & 0xFFC00000u;
  const double scale = bits<double>(uint64_t(top ^ 0x7FD00000u) << 32), ms = F::mul(m, scale);
  double q = F::mul(F::mul(low[N - 2], scale), F::mul(low[N - 2], scale));
  for (int k = N - 3; k >= 0; --k) q = F::fma(F::mul(low[k], scale), F::mul(low[k], scale), q);
  q = F::fma(ms, ms, q);
  const double c = reciprocal ? q : fmin_fp64(q, 0x1.fffffffffffffp+1023), r = F::high_unit<true>(c), rr = F::mul(r, r);
  const double e = F::fma(c, rr != rr ? rr : -rr, 1.0), t = F::fma(F::fma(e, 0.375, 0.5), F::mul(e, r), r);
  if (reciprocal) return m == __builtin_inf() ? 0.0 : sum > 0.0 ? F::mul(scale, t) : F::add(sum, __builtin_inf());
  const double back = F::mul(bits<double>(uint64_t(top | 0x100000u) << 32), F::mul(q, t));
  return uint32_t(bits<uint64_t>(m) >> 32) < 0x7FF00000u ? (sum > m ? back : sum) : m;
}
// rhypot of FP64 numbers, as in CUDA 13.0 and 13.5: the |v| ordered as words (a NaN keeps its sign, so a negative one is the largest), both scaled by about 1 / the larger, the root of the sum of squares from
// rsqrt.approx.ftz.f64 refined once and scaled back. An infinite answer becomes an infinity for a 0 and 0 for an infinity, a NaN the sum; an infinite smaller one 0.
static inline double rhypot_fp64(double x, double y) {
  using F = Fp64;
  const uint64_t ax = x != x ? bits<uint64_t>(x) : bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu, ay = y != y ? bits<uint64_t>(y) : bits<uint64_t>(y) & 0x7FFFFFFFFFFFFFFFu;
  const double lo = bits<double>(ay < ax ? ay : ax), hi = bits<double>(ax > ay ? ax : ay);
  const double scale = bits<double>(uint64_t((uint32_t(bits<uint64_t>(hi) >> 32) & 0xFFC00000u) ^ 0x7FD00000u) << 32);
  const double l = F::mul(scale, lo), h = F::mul(scale, hi), q = F::fma(h, h, F::mul(l, l)), r = F::high_unit<true>(q), rr = F::mul(r, r);
  const double e = F::fma(q, rr != rr ? rr : -rr, 1.0), v = F::mul(scale, F::fma(F::fma(e, 0.375, 0.5), F::mul(e, r), r));
  if (uint32_t(bits<uint64_t>(v) >> 32) < 0x7FF00000u) return v;
  const double s = hi != hi ? bits<double>(bits<uint64_t>(hi) | 0x0008000000000000u) : hi != __builtin_inf() ? __builtin_inf() : 0.0;  // the GB10 adds lo to a NaN hi and keeps hi
  return lo == __builtin_inf() ? 0.0 : s;
}
}  // namespace device_math
}  // namespace emu
#define CUDA_EMU_MATH_TWO_FP64(name)                                                                         \
  static inline float cuda_emu_##name##f(float x, float y) { return emu::device_math::Functions::name(x, y); } \
  static inline float cuda_emu_##name(float x, float y) { return emu::device_math::Functions::name(x, y); }  \
  template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_##name(T x, U y) { return emu::device_math::name##_fp64(double(x), double(y)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
CUDA_EMU_MATH_TWO_FP64(fdim)
CUDA_EMU_MATH_TWO_FP64(copysign)
CUDA_EMU_MATH_TWO_FP64(nextafter)
CUDA_EMU_MATH_TWO_FP64(fmax)
CUDA_EMU_MATH_TWO_FP64(fmin)
#undef CUDA_EMU_MATH_TWO_FP64
#undef CUDA_EMU_MATH_TWO
#undef CUDA_EMU_MATH_OWN
#undef CUDA_EMU_MATH_ONE
#undef CUDA_EMU_MATH_FLOAT

static inline float cuda_emu_fmaf(float x, float y, float z) { return emu::device_math::Functions::fma(x, y, z); }
static inline float cuda_emu_fma(float x, float y, float z) { return cuda_emu_fmaf(x, y, z); }
template <class T, class U, class V> static inline emu::device_math::Doubles<T, U, V> cuda_emu_fma(T x, U y, V z) { return ::fma(double(x), double(y), double(z)); }
// CUDA's FP64 fma with a rounding mode as its fourth argument, from rounding.h. The macro fma below would hide it otherwise.
static inline double cuda_emu_fma(double x, double y, double z, cudaRoundMode mode) { return ::fma(x, y, z, mode); }
// A second operand of another type, or a second result. X(name, its type)
// ldexp, scalbn and scalbln of an FP64 number, as in CUDA 13.0 and 13.5: one factor, or for a far exponent four, each with about a quarter of it. The result is rounded once: where an earlier
// product is subnormal, the last one is 0. -ftz=true has no part in them.
namespace emu {
namespace device_math {
static inline double ldexp_fp64(double x, int n) {
  n = n < -2099 ? -2099 : n > 2099 ? 2099 : n;
  if (n > -217 && n < 217) return x * bits<double>(uint64_t(n + 1023) << 52);
  const uint64_t all = uint64_t(n + 4092), quarter = all >> 2;
  const double q = bits<double>(quarter << 52);
  return x * bits<double>((all - 3u * quarter) << 52) * q * q * q;
}
static inline double ldexp_fp64(double x, long n) { return ldexp_fp64(x, n < -2099 ? -2099 : n > 2099 ? 2099 : int(n)); }
}  // namespace device_math
}  // namespace emu
#define CUDA_EMU_MATH_PARTS(X) X(ldexp, int) X(scalbn, int) X(scalbln, long)
#define CUDA_EMU_MATH_PART(name, N)                                                                          \
  static inline float cuda_emu_##name##f(float x, N n) { return emu::device_math::Functions::name(x, n); }   \
  static inline float cuda_emu_##name(float x, N n) { return emu::device_math::Functions::name(x, n); }      \
  template <class T> static inline emu::device_math::Doubles<T> cuda_emu_##name(T x, N n) { return emu::device_math::ldexp_fp64(double(x), n); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
CUDA_EMU_MATH_PARTS(CUDA_EMU_MATH_PART)
#undef CUDA_EMU_MATH_PART
#undef CUDA_EMU_MATH_PARTS
// frexp and modf of an FP64 number, as in CUDA 13.0 and 13.5. -ftz=true has no part in them. A NaN keeps its sign and payload and gets quiet, in both results of modf. frexp gives infinity and NaN the
// exponent 0.
namespace emu {
namespace device_math {
static inline double frexp_fp64(double x, int* exponent) {
  const uint64_t w = bits<uint64_t>(x), a = w & 0x7FFFFFFFFFFFFFFFu;
  *exponent = 0;
  if (a > 0x7FF0000000000000u) return bits<double>(w | 0x0008000000000000u);
  if (a == 0u || a == 0x7FF0000000000000u) return x;
  const bool low = a < 0x0010000000000000u;
  const uint64_t v = low ? bits<uint64_t>(x * 0x1p54) : w;
  *exponent = int(v >> 52 & 2047u) - (low ? 1076 : 1022);
  return bits<double>((v & 0x800FFFFFFFFFFFFFu) | 0x3FE0000000000000u);
}
static inline double modf_fp64(double x, double* whole) {
  const uint64_t w = bits<uint64_t>(x), a = w & 0x7FFFFFFFFFFFFFFFu, sign = w ^ a, e = a >> 52;
  if (a > 0x7FF0000000000000u) return *whole = bits<double>(w | 0x0008000000000000u);
  *whole = bits<double>(e < 1023u ? sign : e < 1075u ? w & ~(0x000FFFFFFFFFFFFFu >> (e - 1023u)) : w);
  return x == *whole ? bits<double>(sign) : x - *whole;
}
}  // namespace device_math
}  // namespace emu
static inline float cuda_emu_frexpf(float x, int* n) { return emu::device_math::Functions::frexp(x, n); }
static inline float cuda_emu_frexp(float x, int* n) { return cuda_emu_frexpf(x, n); }
static inline double cuda_emu_frexp(double x, int* n) { return emu::device_math::frexp_fp64(x, n); }
static inline float cuda_emu_modff(float x, float* n) { return emu::device_math::Functions::modf(x, n); }
static inline float cuda_emu_modf(float x, float* n) { return cuda_emu_modff(x, n); }
static inline double cuda_emu_modf(double x, double* n) { return emu::device_math::modf_fp64(x, n); }
static inline float cuda_emu_remquof(float x, float y, int* n) { return emu::device_math::Functions::remquo(x, y, n); }
static inline float cuda_emu_remquo(float x, float y, int* n) { return cuda_emu_remquof(x, y, n); }
static inline double cuda_emu_remquo(double x, double y, int* n) { return emu::device_math::remquo_fp64(x, y, n); }
// nanf as in CUDA 13.0 and 13.5 on a GB10: the tag is a number in C's way, hexadecimal after 0x or 0X, octal after a 0, else decimal, which has to fill the whole tag;
// one that is too large gives the largest number of 64 bits. Its low 22 bits are the payload of the quiet NaN 7FC00000. Any other tag, the empty one too, gives 7FC00000.
static inline uint64_t cuda_emu_nan_tag(const char* tag) {  // the number of a tag as nanf and nan read it, the largest of 64 bits if it is too large, and 0 for any other tag
  uint64_t n = 0, base = 10;
  if (tag[0] == '0' && (tag[1] == 'x' || tag[1] == 'X') && tag[2]) base = 16, tag += 2;
  else if (tag[0] == '0') base = 8;
  bool high = false;
  for (const char* c = tag; *c; ++c) {
    const unsigned d = *c >= '0' && *c <= '9' ? unsigned(*c - '0') : *c >= 'a' && *c <= 'f' ? unsigned(*c - 'a' + 10) : *c >= 'A' && *c <= 'F' ? unsigned(*c - 'A' + 10) : 99u;
    if (d >= base) return 0;
    high |= n > (~uint64_t(0) - d) / base;
    n = n * base + d;
  }
  return high ? ~uint64_t(0) : n;
}
static inline float cuda_emu_nanf(const char* tag) { return emu::bits<float>(0x7FC00000u | (uint32_t(cuda_emu_nan_tag(tag)) & 0x3FFFFFu)); }
// nan of a double: the same tag, its low 51 bits the payload of 7FF8000000000000.
static inline double cuda_emu_nan(const char* tag) { return emu::bits<double>(0x7FF8000000000000u | (cuda_emu_nan_tag(tag) & 0x7FFFFFFFFFFFFu)); }
namespace std {
using ::cuda_emu_nanf; using ::cuda_emu_nan;
using ::cuda_emu_fma; using ::cuda_emu_fmaf; using ::cuda_emu_frexp; using ::cuda_emu_frexpf; using ::cuda_emu_modf; using ::cuda_emu_modff; using ::cuda_emu_remquo; using ::cuda_emu_remquof;
}
static inline void cuda_emu_sincosf(float x, float* s, float* c) { emu::device_math::Functions::sincos(x, s, c); }
static inline void cuda_emu_sincos(float x, float* s, float* c) { cuda_emu_sincosf(x, s, c); }
static inline void cuda_emu_sincos(double x, double* s, double* c) { ::sincos(x, s, c); }
static inline void cuda_emu_sincospif(float x, float* s, float* c) { emu::device_math::Functions::sincospi(x, s, c); }
static inline void cuda_emu_sincospi(float x, float* s, float* c) { cuda_emu_sincospif(x, s, c); }
static inline void cuda_emu_sincospi(double x, double* s, double* c) { emu::device_math::fp64::sincospi(x, s, c); }
static inline float cuda_emu_rhypotf(float x, float y) { return emu::device_math::Functions::rhypot(x, y); }
static inline float cuda_emu_norm3df(float x, float y, float z) { return emu::device_math::Functions::norm3d(x, y, z); }
static inline float cuda_emu_rnorm3df(float x, float y, float z) { return emu::device_math::Functions::rnorm3d(x, y, z); }
static inline float cuda_emu_norm4df(float x, float y, float z, float w) { return emu::device_math::Functions::norm4d(x, y, z, w); }
static inline float cuda_emu_rnorm4df(float x, float y, float z, float w) { return emu::device_math::Functions::rnorm4d(x, y, z, w); }
static inline float cuda_emu_rhypot(float x, float y) { return cuda_emu_rhypotf(x, y); }
static inline float cuda_emu_norm3d(float x, float y, float z) { return cuda_emu_norm3df(x, y, z); }
static inline float cuda_emu_rnorm3d(float x, float y, float z) { return cuda_emu_rnorm3df(x, y, z); }
static inline float cuda_emu_norm4d(float x, float y, float z, float w) { return cuda_emu_norm4df(x, y, z, w); }
static inline float cuda_emu_rnorm4d(float x, float y, float z, float w) { return cuda_emu_rnorm4df(x, y, z, w); }
template <class T, class U> static inline emu::device_math::Doubles<T, U> cuda_emu_rhypot(T x, U y) { return emu::device_math::rhypot_fp64(double(x), double(y)); }
template <class T, class U, class V> static inline emu::device_math::Doubles<T, U, V> cuda_emu_norm3d(T x, U y, V z) {
  return emu::device_math::norm_fp64<3>({double(x), double(y), double(z)}, false);
}
template <class T, class U, class V> static inline emu::device_math::Doubles<T, U, V> cuda_emu_rnorm3d(T x, U y, V z) {
  return emu::device_math::norm_fp64<3>({double(x), double(y), double(z)}, true);
}
template <class T, class U, class V, class W> static inline emu::device_math::Doubles<T, U, V, W> cuda_emu_norm4d(T x, U y, V z, W w) {
  return emu::device_math::norm_fp64<4>({double(x), double(y), double(z), double(w)}, false);
}
template <class T, class U, class V, class W> static inline emu::device_math::Doubles<T, U, V, W> cuda_emu_rnorm4d(T x, U y, V z, W w) {
  return emu::device_math::norm_fp64<4>({double(x), double(y), double(z), double(w)}, true);
}
namespace std { using ::cuda_emu_rhypot; using ::cuda_emu_norm3d; using ::cuda_emu_rnorm3d; using ::cuda_emu_norm4d; using ::cuda_emu_rnorm4d; }

static inline float normf(int dim, float const* p) { return emu::device_math::Functions::norm(dim, p); }
static inline float rnormf(int dim, float const* p) { return emu::device_math::Functions::rnorm(dim, p); }

namespace emu {
namespace device_math {
// norm(dim, p) and rnorm(dim, p) of FP64 numbers, as in CUDA 13.0 and 13.5: m the largest |p[i]| by a chain of max (p[0] read whatever dim is), a scale of
// about 1 / m from m's high word, the sum in fmas of the scaled squares with the first of the largest left out and added last. norm takes the root as m
// and norm3d do (rsqrt.approx.ftz.f64 of the sum, at most DBL_MAX, refined once, times the sum) and gives m where the rest sums to 0 and from an infinity or a NaN on; rnorm takes
// rsqrt.approx.f64 refined once (Fp64::rsqrt_refined) and gives 0 for an infinite m.
static inline double norm_dim_fp64(int dim, const double* p, bool reciprocal) {
  using F = Fp64;
  const auto magnitude = [](double v) { return v != v ? v : bits<double>(bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu); };  // abs.f64 leaves a NaN
  double m = F::add(-0.0, magnitude(p[0]));
  for (int i = 1; i < dim; ++i) m = fmax_fp64(magnitude(p[i]), m);
  const uint32_t top = uint32_t(bits<uint64_t>(m) >> 32) & 0xFFC00000u;
  const double scale = bits<double>(uint64_t(top ^ 0x7FD00000u) << 32), ms = F::mul(scale, m);
  double s = 0.0;
  bool left_out = false;
  for (int i = 0; i < dim; ++i) {
    const double t = F::mul(scale, magnitude(p[i]));
    if (!left_out && t == ms) left_out = true;
    else s = F::fma(t, t, s);
  }
  const double q = F::fma(ms, ms, s);
  if (reciprocal) return m == __builtin_inf() ? 0.0 : F::mul(scale, F::rsqrt_refined(q));
  const double c = fmin_fp64(q, 0x1.fffffffffffffp+1023), r = F::high_unit<true>(c), rr = F::mul(r, r);
  const double e = F::fma(c, rr != rr ? rr : -rr, 1.0), y = F::fma(F::fma(e, 0.375, 0.5), F::mul(r, e), r);
  return s != 0.0 && uint32_t(bits<uint64_t>(m) >> 32) < 0x7FF00000u ? F::mul(F::mul(q, y), bits<double>(uint64_t(top + 0x100000u) << 32)) : m;
}
}  // namespace device_math
}  // namespace emu
static inline double rnorm(int dim, double const* p) { return emu::device_math::norm_dim_fp64(dim, p, true); }

// CUDA's overloads of min and max, and the six functions with names of their own, as in CUDA 13.0 and 13.5. For numbers they are fmin and fmax: a NaN gives the other number and -0 lies below 0. A float beside a
// double becomes a double, with -ftz=true a subnormal one as 0 and a NaN as 7FFFFFFF; if both are NaN the answer is that of the float, which nvcc makes the second operand. A signed number beside an unsigned
// one of its size becomes unsigned. Behind cuda_emu.h they stand before its template for two of a type.
#define CUDA_EMU_MATH_ORDER(f, before)                                                                                                         \
  static inline int f(int a, int b) { return b before a ? b : a; }                                                                             \
  static inline unsigned u##f(unsigned a, unsigned b) { return b before a ? b : a; }                                                           \
  static inline long long ll##f(long long a, long long b) { return b before a ? b : a; }                                                       \
  static inline unsigned long long ull##f(unsigned long long a, unsigned long long b) { return b before a ? b : a; }                           \
  static inline unsigned f(unsigned a, unsigned b) { return u##f(a, b); }                                                                      \
  static inline unsigned f(int a, unsigned b) { return u##f(unsigned(a), b); }                                                                 \
  static inline unsigned f(unsigned a, int b) { return u##f(a, unsigned(b)); }                                                                 \
  static inline long f(long a, long b) { return b before a ? b : a; }                                                                          \
  static inline unsigned long f(unsigned long a, unsigned long b) { return b before a ? b : a; }                                               \
  static inline unsigned long f(long a, unsigned long b) { return f((unsigned long)a, b); }                                                    \
  static inline unsigned long f(unsigned long a, long b) { return f(a, (unsigned long)b); }                                                    \
  static inline long long f(long long a, long long b) { return ll##f(a, b); }                                                                  \
  static inline unsigned long long f(unsigned long long a, unsigned long long b) { return ull##f(a, b); }                                      \
  static inline unsigned long long f(long long a, unsigned long long b) { return ull##f((unsigned long long)a, b); }                           \
  static inline unsigned long long f(unsigned long long a, long long b) { return ull##f(a, (unsigned long long)b); }                           \
  static inline float f(float a, float b) { return cuda_emu_f##f(a, b); }                                                                      \
  static inline double f(double a, double b) { return cuda_emu_f##f(a, b); }                                                                   \
  static inline double f(float a, double b) { return cuda_emu_f##f(b, emu::device_math::Functions::wide(a)); }                                 \
  static inline double f(double a, float b) { return cuda_emu_f##f(a, emu::device_math::Functions::wide(b)); }
CUDA_EMU_MATH_ORDER(min, <)
CUDA_EMU_MATH_ORDER(max, >)
#undef CUDA_EMU_MATH_ORDER
// CUDA's headers for libstdc++ do not declare powif: a program does, as extern "C" __device__ float powif(float, int). pow(float, int) is a double there.
extern "C" {
static inline float cuda_emu_powif(float x, int n) { return emu::device_math::Functions::powi(x, n); }
}
static inline float cuda_emu_fabsf(float x) { return emu::device_math::Functions::abs(x); }  // of a NaN 7FFFFFFF
static inline float cuda_emu_fabs(float x) { return cuda_emu_fabsf(x); }
template <class T> static inline emu::device_math::Doubles<T> cuda_emu_fabs(T x) { return ::fabs(double(x)); }
static_assert(sizeof(long) == 8, "long has 64 bits, as for CUDA on Linux");
#define CUDA_EMU_MATH_WHOLE(name, T, value)                                                                  \
  static inline T cuda_emu_##name##f(float x) { return static_cast<T>(emu::device_math::Functions::value(x)); } \
  static inline T cuda_emu_##name(float x) { return cuda_emu_##name##f(x); }                                 \
  template <class U, class = emu::device_math::Doubles<U>> static inline T cuda_emu_##name(U x) { return emu::device_math::fp64::name(double(x)); } \
  namespace std { using ::cuda_emu_##name; using ::cuda_emu_##name##f; }
static inline int cuda_emu_ilogbf(float x) { return emu::device_math::Functions::ilogb(x); }
static inline int cuda_emu_ilogb(float x) { return cuda_emu_ilogbf(x); }
template <class T, class = emu::device_math::Doubles<T>> static inline int cuda_emu_ilogb(T x) { return emu::device_math::Fp64::ilogb(double(x)); }
namespace std { using ::cuda_emu_ilogb; using ::cuda_emu_ilogbf; }
CUDA_EMU_MATH_WHOLE(lround, long, template to_int64<false>)
CUDA_EMU_MATH_WHOLE(llround, long long, template to_int64<false>)
CUDA_EMU_MATH_WHOLE(lrint, long, template to_int64<true>)
CUDA_EMU_MATH_WHOLE(llrint, long long, template to_int64<true>)
#undef CUDA_EMU_MATH_WHOLE
namespace std { using ::cuda_emu_fabs; using ::cuda_emu_fabsf; }
// abs(float) and std::abs(float) are fabsf for CUDA. No macro: include/bits/std_abs.h leaves room for this function, so members called abs stay, and so do the overloads of
// other types. In a constant expression, where the library's works as well, the value is the same.
#ifdef CUDA_EMULATOR_STD_ABS_H
namespace std {
static inline constexpr float abs(float x) noexcept {
  if (!__builtin_is_constant_evaluated()) return emu::device_math::Functions::abs(x);
  return x != x ? __builtin_nanf("0x7fffff") : emu::fast_math::kFtz && x > -0x1p-126f && x < 0x1p-126f ? 0.0f : __builtin_fabsf(x);
}
}  // namespace std
using std::abs;
#elif defined(__GLIBCXX__)
#error "the emulator's include directories have to stand before those of the C++ library, or std::abs(float) stays the host's"
#endif

// The functions of rounding.h and approx_unit.h that have three of these names, for the emulator's headers that a file includes after this one.
namespace emu {
namespace approx_unit {
inline uint32_t cuda_emu_rsqrt(uint32_t x) { return rsqrt(x); }
}  // namespace approx_unit
namespace rounding {
template <class F, Mode mode, class T> inline T cuda_emu_fma(T a, T b, T c) { return fma<F, mode>(a, b, c); }
template <class F, Mode mode, class T> inline T cuda_emu_sqrt(T a) { return sqrt<F, mode>(a); }
}  // namespace rounding
}  // namespace emu

// The Bessel functions. As in CUDA j0(float) stands beside the C library's j0(double), so these names, which are also those of many a variable, are no macros.
#define CUDA_EMU_BESSEL(name)                                                                                \
  static inline float cuda_emu_##name##f(float x) { return emu::device_math::Functions::name(x); }           \
  static inline float name(float x) { return emu::device_math::Functions::name(x); }
CUDA_EMU_BESSEL(j0)
CUDA_EMU_BESSEL(j1)
CUDA_EMU_BESSEL(y0)
CUDA_EMU_BESSEL(y1)
CUDA_EMU_BESSEL(cyl_bessel_i0)
CUDA_EMU_BESSEL(cyl_bessel_i1)
#undef CUDA_EMU_BESSEL
static inline double cyl_bessel_i0(double x) { return emu::device_math::Fp64::bessel_i0(x); }
static inline double cyl_bessel_i1(double x) { return emu::device_math::Fp64::bessel_i1(x); }
static inline float cuda_emu_jnf(int n, float x) { return emu::device_math::Functions::jn(n, x); }
static inline float cuda_emu_ynf(int n, float x) { return emu::device_math::Functions::yn(n, x); }
static inline float jn(int n, float x) { return cuda_emu_jnf(n, x); }
static inline float yn(int n, float x) { return cuda_emu_ynf(n, x); }
template <class T> float cyl_bessel_i0(T) = delete;  // CUDA has them for double, the C library does not
template <class T> float cyl_bessel_i1(T) = delete;

// CUDA's names behind signbit, isnan, isinf and isfinite. They give 1 or 0. glibc has functions of these names whose int says more: __signbitf gives the sign bit where it stands, __isinf -1 for -infinity.
// signbit, isnan, isinf and isfinite themselves are the C++ library's, which look at the bits as a GB10 does.
#define CUDA_EMU_CLASS(name, T, W, value)                                                                    \
  static inline int cuda_emu_class_##name(T x) {                                                             \
    const W w = emu::bits<W>(x), one = 1u, sign = one << (8 * sizeof w - 1), a = w & ~sign, infinity = sizeof w == 4 ? W(0x7F800000u) : W(0x7FF0000000000000u); \
    (void)a, (void)infinity;                                                                                 \
    return int(value);                                                                                       \
  }
CUDA_EMU_CLASS(signbit, double, uint64_t, w >= sign)
CUDA_EMU_CLASS(signbitf, float, uint32_t, w >= sign)
CUDA_EMU_CLASS(isnan, double, uint64_t, a > infinity)
CUDA_EMU_CLASS(isnanf, float, uint32_t, a > infinity)
CUDA_EMU_CLASS(isinf, double, uint64_t, a == infinity)
CUDA_EMU_CLASS(isinff, float, uint32_t, a == infinity)
CUDA_EMU_CLASS(finite, double, uint64_t, a < infinity)
CUDA_EMU_CLASS(finitef, float, uint32_t, a < infinity)
#undef CUDA_EMU_CLASS
// The long double forms. nvcc makes a long double a double in device code. CUDA 13.0 gives the class of that double. CUDA 13.5 widens it to 128 bits and its
// functions take the low 64 bits of those as a double: the last four bits of the fraction at the top, or the bits behind a subnormal's first one.
template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static inline uint64_t cuda_emu_class_long_word(long double x) {
  static_assert(Toolkit == 13000 || Toolkit == 13050, "the sequence is known for CUDA 13.0 and 13.5");
  const uint64_t w = emu::bits<uint64_t>(double(x)), f = w << 12;
  if (Toolkit == 13000) return w;
  if (w >> 52 & 0x7FF) return f << 48;
  const int z = f ? __builtin_clzll(f) + 49 : 64;
  return z < 64 ? f << z : 0;
}
#define CUDA_EMU_CLASS(name, value)                                                                                           \
  template <int Toolkit = CUDA_EMU_MATH_TOOLKIT> static inline int cuda_emu_class_##name(long double x) {                                        \
    const uint64_t w = cuda_emu_class_long_word<Toolkit>(x), a = w & ~(uint64_t(1) << 63), infinity = 0x7FF0000000000000u; \
    (void)a, (void)infinity;                                                                                                   \
    return int(value);                                                                                                         \
  }
CUDA_EMU_CLASS(signbitl, w >> 63)
CUDA_EMU_CLASS(isnanl, a > infinity)
CUDA_EMU_CLASS(isinfl, a == infinity)
CUDA_EMU_CLASS(finitel, a < infinity)
#undef CUDA_EMU_CLASS
#undef __signbit
#define __signbit cuda_emu_class_signbit
#undef __signbitf
#define __signbitf cuda_emu_class_signbitf
#undef __isnan
#define __isnan cuda_emu_class_isnan
#undef __isnanf
#define __isnanf cuda_emu_class_isnanf
#undef __isinf
#define __isinf cuda_emu_class_isinf
#undef __isinff
#define __isinff cuda_emu_class_isinff
#undef __finite
#define __finite cuda_emu_class_finite
#undef __finitef
#define __finitef cuda_emu_class_finitef
#undef __signbitl
#define __signbitl cuda_emu_class_signbitl
#undef __isnanl
#define __isnanl cuda_emu_class_isnanl
#undef __isinfl
#define __isinfl cuda_emu_class_isinfl
#undef __finitel
#define __finitel cuda_emu_class_finitel

#undef sin
#define sin cuda_emu_sin
#undef sinf
#define sinf cuda_emu_sinf
#undef cos
#define cos cuda_emu_cos
#undef cosf
#define cosf cuda_emu_cosf
#undef tan
#define tan cuda_emu_tan
#undef tanf
#define tanf cuda_emu_tanf
#undef exp
#define exp cuda_emu_exp
#undef expf
#define expf cuda_emu_expf
#undef exp2
#define exp2 cuda_emu_exp2
#undef exp2f
#define exp2f cuda_emu_exp2f
namespace emu {
namespace device_math {
namespace fp64 {
namespace hostlibc {
using F = Fp64;
static const double kExpm1[10] = {0x1.af86d8ebd13cdp-26, 0x1.27e5092ba033dp-22, 0x1.71dde6c5f9da1p-19, 0x1.a01a018d034e6p-16, 0x1.a01a01b3b694p-13, 0x1.6c16c16c1b5ddp-10, 0x1.111111110f74dp-7, 0x1.555555555554dp-5, 0x1.5555555555557p-3, 0.5};
static inline double expm1_series(double r) { return F::fma(r, F::mul(r, F::poly(r, 0x1.1f4076acd15b6p-29, kExpm1)), r); }
// expm1: from |x| = 0.4055 on 2^j (e^h - 1) + 2^j - 1, 2^1023 twice for j = 1024; below it the series of x itself. A high word of 0 gives x, x <= -53
// (by the high word read as FP32) gives -1, x >= 709.78 an infinity, a NaN x + x.
static inline double expm1(double x) {
  const uint32_t hi = uint32_t(bits<uint64_t>(x) >> 32);
  const float hf = bits<float>(hi);
  if (!(hf > -0x1.95p+1f) || hf >= 0x1.0c5c86p+2f) return x != x ? F::add(x, x) : int32_t(hi) < 0 ? -1.0 : __builtin_inf();
  const double k = F::fma(x, 0x1.71547652b82fep+0, 0x1.8p+52), n = F::add(k, -0x1.8p+52);
  const uint32_t twice = hi << 1;
  const bool big = twice >= 0x7FB3E647u;
  const uint32_t j = big ? uint32_t(bits<uint64_t>(k)) : 0u;
  const double s = bits<double>(uint64_t(j != 0x400u ? (j << 20) + 0x3FF00000u : 0x7FE00000u) << 32);
  const double r = big ? F::fma(n, -0x1.abc9e3b39803fp-56, F::fma(n, -0x1.62e42fefa39efp-1, x)) : x, v = F::fma(expm1_series(r), s, F::add(s, -1.0));
  return twice == 0u ? x : j != 0x400u ? v : F::add(v, v);
}
}  // namespace hostlibc
}  // namespace fp64
}  // namespace device_math
}  // namespace emu

template <> inline double cuda_emu_expm1(double x) { return emu::device_math::fp64::hostlibc::expm1(double(x)); }
#undef expm1
#define expm1 cuda_emu_expm1
#undef expm1f
#define expm1f cuda_emu_expm1f
#undef sinh
#define sinh cuda_emu_sinh
#undef sinhf
#define sinhf cuda_emu_sinhf
#undef cosh
#define cosh cuda_emu_cosh
#undef coshf
#define coshf cuda_emu_coshf
#undef tanh
#define tanh cuda_emu_tanh
#undef tanhf
#define tanhf cuda_emu_tanhf
#undef log
#define log cuda_emu_log
#undef logf
#define logf cuda_emu_logf
#undef log10
#define log10 cuda_emu_log10
#undef log10f
#define log10f cuda_emu_log10f
#undef log2
#define log2 cuda_emu_log2
#undef log2f
#define log2f cuda_emu_log2f
#undef log1p
#define log1p cuda_emu_log1p
#undef log1pf
#define log1pf cuda_emu_log1pf
#undef logb
#define logb cuda_emu_logb
#undef logbf
#define logbf cuda_emu_logbf
#undef asinh
#define asinh cuda_emu_asinh
#undef asinhf
#define asinhf cuda_emu_asinhf
#undef acosh
#define acosh cuda_emu_acosh
#undef acoshf
#define acoshf cuda_emu_acoshf
#undef atanh
#define atanh cuda_emu_atanh
#undef atanhf
#define atanhf cuda_emu_atanhf
#undef asin
#define asin cuda_emu_asin
#undef asinf
#define asinf cuda_emu_asinf
#undef acos
#define acos cuda_emu_acos
#undef acosf
#define acosf cuda_emu_acosf
#undef atan
#define atan cuda_emu_atan
#undef atanf
#define atanf cuda_emu_atanf
#undef cbrt
#define cbrt cuda_emu_cbrt
#undef cbrtf
#define cbrtf cuda_emu_cbrtf
#undef erf
#define erf cuda_emu_erf
#undef erff
#define erff cuda_emu_erff
#undef erfc
#define erfc cuda_emu_erfc
#undef erfcf
#define erfcf cuda_emu_erfcf
#undef lgamma
#define lgamma cuda_emu_lgamma
#undef lgammaf
#define lgammaf cuda_emu_lgammaf
#undef tgamma
#define tgamma cuda_emu_tgamma
#undef tgammaf
#define tgammaf cuda_emu_tgammaf
#undef sqrt
#define sqrt cuda_emu_sqrt
#undef sqrtf
#define sqrtf cuda_emu_sqrtf
#undef floor
#define floor cuda_emu_floor
#undef floorf
#define floorf cuda_emu_floorf
#undef ceil
#define ceil cuda_emu_ceil
#undef ceilf
#define ceilf cuda_emu_ceilf
#undef trunc
#define trunc cuda_emu_trunc
#undef truncf
#define truncf cuda_emu_truncf
#undef rint
#define rint cuda_emu_rint
#undef rintf
#define rintf cuda_emu_rintf
#undef nearbyint
#define nearbyint cuda_emu_nearbyint
#undef nearbyintf
#define nearbyintf cuda_emu_nearbyintf
#undef round
#define round cuda_emu_round
#undef roundf
#define roundf cuda_emu_roundf
#undef exp10
#define exp10 cuda_emu_exp10
#undef exp10f
#define exp10f cuda_emu_exp10f
#undef sinpi
#define sinpi cuda_emu_sinpi
#undef sinpif
#define sinpif cuda_emu_sinpif
#undef cospi
#define cospi cuda_emu_cospi
#undef cospif
#define cospif cuda_emu_cospif
#undef rsqrt
#define rsqrt cuda_emu_rsqrt
#undef rsqrtf
#define rsqrtf cuda_emu_rsqrtf
#undef rcbrt
#define rcbrt cuda_emu_rcbrt
#undef rcbrtf
#define rcbrtf cuda_emu_rcbrtf
#undef erfcx
#define erfcx cuda_emu_erfcx
#undef erfcxf
#define erfcxf cuda_emu_erfcxf
#undef normcdf
#define normcdf cuda_emu_normcdf
#undef normcdff
#define normcdff cuda_emu_normcdff
#undef erfinv
#define erfinv cuda_emu_erfinv
#undef erfinvf
#define erfinvf cuda_emu_erfinvf
#undef erfcinv
#define erfcinv cuda_emu_erfcinv
#undef erfcinvf
#define erfcinvf cuda_emu_erfcinvf
#undef normcdfinv
#define normcdfinv cuda_emu_normcdfinv
#undef normcdfinvf
#define normcdfinvf cuda_emu_normcdfinvf
#undef pow
#define pow cuda_emu_pow
#undef powf
#define powf cuda_emu_powf
namespace emu {
namespace device_math {
namespace fp64 {
namespace hostlibc {
using F = Fp64;
static inline double neg(double x) { return x != x ? x : -x; }
static inline double abs_keep(double x) { return x != x ? x : bits<double>(bits<uint64_t>(x) & 0x7FFFFFFFFFFFFFFFu); }
static inline double with_sign_of(double v, double x) { return bits<double>((bits<uint64_t>(v) & 0x7FFFFFFFFFFFFFFFu) | (bits<uint64_t>(x) & 0x8000000000000000u)); }
static const double kAtan[18] = {0x1.d3b63dbb65b49p-13, -0x1.312788dde082ep-10, 0x1.f9690c8249315p-9, -0x1.2cf5aabc7cf0dp-7, 0x1.162b0b2a3bfdep-6, -0x1.a7256feb6fc6bp-6, 0x1.171560ce4a489p-5, -0x1.4f44d841450e4p-5, 0x1.7ee3d3f36bb95p-5, -0x1.ad32ae04a9fd1p-5, 0x1.e17813d66954fp-5, -0x1.11089ca9a5bcdp-4, 0x1.3b12b2db51738p-4, -0x1.745d022f8dc5cp-4, 0x1.c71c709dfe927p-4, -0x1.2492491fa1744p-3, 0x1.99999999840d2p-3, -0x1.555555555544cp-2};
static inline double atan_series(double t) { return F::fma(F::mul(F::mul(t, t), F::poly(F::mul(t, t), -0x1.53e1d2a25ff7ep-16, kAtan)), t, t); }
static inline double atan2(double y, double x) {
  const double ay = F::add(-0.0, abs_keep(y)), ax = F::add(-0.0, abs_keep(x)), sum = F::add(abs_keep(y), abs_keep(x));
  const bool steep = abs_keep(y) > abs_keep(x), right = int32_t(bits<uint64_t>(x) >> 32) >= 0;
  const double den = steep ? ay : ax, num = steep ? ax : ay, q = rounding::div<rounding::F64, rounding::rn>(num, den), t = atan_series(q);
  double v;
  if (steep) v = F::add(right ? F::add(-0.0, neg(t)) : t, 0x1.921fb54442d18p+0);
  else v = right ? t : F::add(neg(t), 0x1.921fb54442d18p+1);
  if (den != 0.0) {
    if (!(abs_keep(x) != abs_keep(y))) v = right ? 0x1.921fb54442d18p-1 : 0x1.2d97c7f3321d2p+1;
  } else v = right ? 0.0 : 0x1.921fb54442d18p+1;
  return sum != sum ? sum : with_sign_of(v, y);
}
}  // namespace hostlibc
}  // namespace fp64
}  // namespace device_math
}  // namespace emu

template <> inline double cuda_emu_atan2(double y, double x) { return emu::device_math::fp64::hostlibc::atan2(double(y), double(x)); }
#undef atan2
#define atan2 cuda_emu_atan2
#undef atan2f
#define atan2f cuda_emu_atan2f
#undef fmod
#define fmod cuda_emu_fmod
#undef fmodf
#define fmodf cuda_emu_fmodf
#undef remainder
#define remainder cuda_emu_remainder
#undef remainderf
#define remainderf cuda_emu_remainderf
#undef hypot
#define hypot cuda_emu_hypot
#undef hypotf
#define hypotf cuda_emu_hypotf
#undef fdim
#define fdim cuda_emu_fdim
#undef fdimf
#define fdimf cuda_emu_fdimf
#undef copysign
#define copysign cuda_emu_copysign
#undef copysignf
#define copysignf cuda_emu_copysignf
#undef nextafter
#define nextafter cuda_emu_nextafter
#undef nextafterf
#define nextafterf cuda_emu_nextafterf
#undef fmax
#define fmax cuda_emu_fmax
#undef fmaxf
#define fmaxf cuda_emu_fmaxf
#undef fmin
#define fmin cuda_emu_fmin
#undef fminf
#define fminf cuda_emu_fminf
#undef fma
#define fma cuda_emu_fma
#undef fmaf
#define fmaf cuda_emu_fmaf
#undef ldexp
#define ldexp cuda_emu_ldexp
#undef ldexpf
#define ldexpf cuda_emu_ldexpf
#undef scalbn
#define scalbn cuda_emu_scalbn
#undef scalbnf
#define scalbnf cuda_emu_scalbnf
#undef scalbln
#define scalbln cuda_emu_scalbln
#undef scalblnf
#define scalblnf cuda_emu_scalblnf
#undef frexp
#define frexp cuda_emu_frexp
#undef frexpf
#define frexpf cuda_emu_frexpf
#undef nanf
#define nanf cuda_emu_nanf
#undef nan
#define nan(tag) cuda_emu_nan(tag)  // a call alone: rounding::Number::nan and the like stay. half.h has a nan(a) of its own, renamed with each of its uses on the same side of this header
#undef modf
#define modf cuda_emu_modf
#undef modff
#define modff cuda_emu_modff
#undef remquo
#define remquo cuda_emu_remquo
#undef remquof
#define remquof cuda_emu_remquof
#undef sincos
#define sincos cuda_emu_sincos
#undef sincosf
#define sincosf cuda_emu_sincosf
#undef sincospi
#define sincospi cuda_emu_sincospi
#undef sincospif
#define sincospif cuda_emu_sincospif
#undef rhypotf
#define rhypotf cuda_emu_rhypotf
#undef rhypot
#define rhypot cuda_emu_rhypot
#undef norm3d
#define norm3d cuda_emu_norm3d
#undef rnorm3d
#define rnorm3d cuda_emu_rnorm3d
#undef norm4d
#define norm4d cuda_emu_norm4d
#undef rnorm4d
#define rnorm4d cuda_emu_rnorm4d
#undef norm3df
#define norm3df cuda_emu_norm3df
#undef rnorm3df
#define rnorm3df cuda_emu_rnorm3df
#undef norm4df
#define norm4df cuda_emu_norm4df
#undef rnorm4df
#define rnorm4df cuda_emu_rnorm4df
#undef j0f
#define j0f cuda_emu_j0f
#undef j1f
#define j1f cuda_emu_j1f
#undef y0f
#define y0f cuda_emu_y0f
#undef y1f
#define y1f cuda_emu_y1f
#undef cyl_bessel_i0f
#define cyl_bessel_i0f cuda_emu_cyl_bessel_i0f
#undef cyl_bessel_i1f
#define cyl_bessel_i1f cuda_emu_cyl_bessel_i1f
#undef jnf
#define jnf cuda_emu_jnf
#undef ynf
#define ynf cuda_emu_ynf
#undef powif
#define powif cuda_emu_powif
#undef fabs
#define fabs cuda_emu_fabs
#undef fabsf
#define fabsf cuda_emu_fabsf
#undef ilogb
#define ilogb cuda_emu_ilogb
#undef ilogbf
#define ilogbf cuda_emu_ilogbf
#undef lround
#define lround cuda_emu_lround
#undef lroundf
#define lroundf cuda_emu_lroundf
#undef llround
#define llround cuda_emu_llround
#undef llroundf
#define llroundf cuda_emu_llroundf
#undef lrint
#define lrint cuda_emu_lrint
#undef lrintf
#define lrintf cuda_emu_lrintf
#undef llrint
#define llrint cuda_emu_llrint
#undef llrintf
#define llrintf cuda_emu_llrintf

#endif
