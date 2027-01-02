// SPDX-License-Identifier: Apache-2.0
// fast_math sample                 each function in turn: its name, and the 2^20 answers for the sample
// fast_math every FUNCTION PART    the 2^28 answers of a function for the inputs from PART * 2^28 on
// fast_math host                   as sample, with the C library's functions in their place: check.py has to refuse it
// fast_math other                  as sample, for ACCURATE_13_5: the functions of CUDA 13.0, expm1<13000> and erf<13000>
// fast_math at FUNCTION WORD...    the answer for each word, and for ACCURATE_13_5 behind it that of CUDA 13.0's function
// With device.cu (see README.md) the answers are the GPU's.
#include <math.h>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "calls.h"

#define X(name, e) #name,
static const char* const kNames[] = {FUNCTIONS(X)};
#undef X
constexpr int kFunctions = sizeof kNames / sizeof *kNames;

#ifdef WITH_DEVICE
void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all);
#else
// The C library's function, or NaN where it has none. Before the header, which takes its names over.
#ifdef ACCURATE
static float host(int f, float x, float) {
  constexpr float none = __builtin_nanf("");
  switch (f) {
    case 0: return sinf(x);
    case 1: return cosf(x);
    case 2: return tanf(x);
    case 5: return expf(x);
    case 6: return exp2f(x);
    case 7: return exp10f(x);
    case 8: return expm1f(x);
    case 9: return sinhf(x);
    case 10: return coshf(x);
    case 11: return tanhf(x);
    case 12: return logf(x);
    case 13: return log2f(x);
    case 14: return log10f(x);
    case 15: return log1pf(x);
    case 16: return logbf(x);
    case 17: return asinhf(x);
    case 18: return acoshf(x);
    case 19: return atanhf(x);
    case 20: return asinf(x);
    case 21: return acosf(x);
    case 22: return atanf(x);
    case 24: return cbrtf(x);
    case 26: return erff(x);
    case 27: return erfcf(x);
    case 33: return lgammaf(x);
    case 34: return tgammaf(x);
    case 35: return sqrtf(x);
    case 36: return floorf(x);
    case 37: return ceilf(x);
    case 38: return truncf(x);
    case 39: return rintf(x);
    case 40: return nearbyintf(x);
    case 41: return roundf(x);
  }
  return none;
}
#include "device_math.h"
#elif defined(SEVERAL)
static float host(int f, float x, float y) {
  switch (f) {
    case 0: return powf(x, y);
    case 1: return atan2f(x, y);
    case 6: return hypotf(x, y);
    case 25: return sinf(x);
    case 26: return cosf(x);
  }
  return __builtin_nanf("");  // the others have one right answer, or are not there
}
#include "device_math.h"
#elif defined(ACCURATE_13_5)
static float host(int f, float x, float) { return f ? erff(x) : expm1f(x); }
#include "device_math.h"  // whose names are those of CUDA 13.5
static float other(int f, float x) { return f ? emu::device_math::Functions::erf<13000>(x) : emu::device_math::Functions::expm1<13000>(x); }
#elif defined(BESSEL)
static float host(int f, float x, float) {
  if (f > 3 && !(x >= 0)) return __builtin_nanf("");  // the C++ library's are for these
  const auto v = f == 0 ? j0f(x) : f == 1 ? j1f(x) : f == 2 ? y0f(x) : f == 3 ? y1f(x) : x > 100.0f ? __builtin_inff() : f == 4 ? std::cyl_bessel_if(0.0f, x) : std::cyl_bessel_if(1.0f, x);
  return v;
}
#include "device_math.h"
#if BESSEL != CUDA_EMU_MATH_TOOLKIT
#error "the names of the header are the Bessel functions of BESSEL: CUDA_EMU_MATH_TOOLKIT=13000 for 13.0"
#endif
#else
static float host(int f, float x, float y) {
  const float v[] = {sinf(x), cosf(x), tanf(x), sinf(x), cosf(x), expf(x), exp10f(x), logf(x), log2f(x), log10f(x), tanhf(x), powf(x, y)};
  static_assert(sizeof v / sizeof *v == kFunctions, "one for each function");
  return v[f];
}
#include "fast_math.h"
#endif
static float answer(int f, const Words& in) {
  const float x = emu::bits<float>(in.x), y = emu::bits<float>(in.y), z = emu::bits<float>(in.z), w = emu::bits<float>(in.w);
  const int n = in.n;
  float s = 0, c = 0;
  int k = 0, at = 0;
  (void)y, (void)z, (void)w, (void)n, (void)s, (void)c, (void)k;
#define X(name, e) if (f == at++) return e;
  FUNCTIONS(X)
#undef X
  abort();
}
static void answers(uint32_t* out, uint32_t from, uint32_t count, int f, bool all) {
  for (uint32_t i = 0; i < count; ++i) out[i] = emu::bits<uint32_t>(answer(f, all ? every(from + i, f) : sample(from + i, f)));
}
// The addresses and types are those of CUDA's declarations.
#if defined(SEVERAL)
float (*const kTwo[])(float, float) = {powf, atan2f, fmodf, remainderf, hypotf, rhypotf, fdimf, fmaxf, fminf, copysignf, nextafterf};
// One NaN gives the other number, a signaling one too, and -0 lies below 0. The digests of the sample have such pairs of a GB10 as well.
static bool extremes() {
  const uint32_t zero = 0, minus = 0x80000000, one = 0x3F800000, inf = 0x7F800000, nan = 0x7FFFFFFF;
  const struct { uint32_t x, y, max, min; } kPairs[] = {
      {zero, minus, zero, minus}, {minus, zero, zero, minus}, {minus, minus, minus, minus}, {0x7F800001, zero, zero, zero}, {0xFF800001, zero, zero, zero}, {0x7F810000, minus, minus, minus},
      {0xFFBFFFFF, one, one, one}, {one, 0x7F800001, one, one}, {minus, 0xFF800001, minus, minus}, {0x7FC00000, inf, inf, inf}, {0x7F800001, 0xFFC00000, nan, nan}, {0xFF800001, 0x7F800001, nan, nan}};
  bool good = true;
  for (const auto& p : kPairs) {
    const uint32_t a = emu::bits<uint32_t>(fmaxf(emu::bits<float>(p.x), emu::bits<float>(p.y))), b = emu::bits<uint32_t>(fminf(emu::bits<float>(p.x), emu::bits<float>(p.y)));
    if (a != p.max || b != p.min) good = false, fprintf(stderr, "%08X and %08X: fmaxf %08X, not %08X, fminf %08X, not %08X\n", p.x, p.y, a, p.max, b, p.min);
  }
  return good;
}
float (*const kThree[])(float, float, float) = {norm3df, rnorm3df, fmaf};
float (*const kFour[])(float, float, float, float) = {norm4df, rnorm4df};
float (*const kPower[])(float, int) = {ldexpf, scalbnf};
float (*const kPowerLong)(float, long) = scalblnf;
void (*const kBoth[])(float, float*, float*) = {sincosf, sincospif};
static_assert(std::is_same<decltype(pow(1.0f, 1.0f)), float>::value && std::is_same<decltype(std::pow(1.0f, 1.0)), double>::value, "pow(float, float) and pow(float, double)");
#elif defined(BESSEL)
#define X(name, e) name,
float (*const kTypes[])(float) = {FUNCTIONS(X)};
#undef X
// The overloads: CUDA's for float, the C library's for double. The names stay free for variables.
static_assert(std::is_same<decltype(j0(1.0f)), float>::value && std::is_same<decltype(y1(1.0f)), float>::value && std::is_same<decltype(cyl_bessel_i0(1.0f)), float>::value, "j0(float)");
static_assert(std::is_same<decltype(j0(1.0)), double>::value && std::is_same<decltype(y1(1.0)), double>::value, "j0(double)");
struct Box { float x0, y0, x1, y1; };
#elif defined(ACCURATE_13_5)
float (*const kTypes[])(float) = {expm1f, erff};
static_assert(std::is_same<decltype(emu::device_math::Device<true>::erf<13050>(1.0f)), float>::value && std::is_same<decltype(erf(1.0f)), float>::value && std::is_same<decltype(erf(1.0)), double>::value, "the names behind the macro");
static_assert(std::is_same<decltype(emu::device_math::Device<true>::expm1<13050>(1.0f)), float>::value && std::is_same<decltype(expm1(1.0f)), float>::value && std::is_same<decltype(expm1(1.0)), double>::value, "the names behind the macro");
#elif defined(ACCURATE)
#define X(name, e) name,
float (*const kTypes[])(float) = {FUNCTIONS(X)};
#undef X
// The overloads: float to float by these functions, double and whole numbers to double by the C library.
static_assert(std::is_same<decltype(sin(1.0f)), float>::value && std::is_same<decltype(std::sin(1.0f)), float>::value, "sin(float)");
static_assert(std::is_same<decltype(sin(1.0)), double>::value && std::is_same<decltype(std::sin(1)), double>::value, "sin(double) and sin(int)");
#else
float (*const kOne[])(float) = {__sinf, __cosf, __tanf, __expf, __exp10f, __logf, __log2f, __log10f, __tanhf};
float (*const kTwo)(float, float) = __powf;
void (*const kBoth)(float, float*, float*) = __sincosf;
#endif
#endif

int main(int argc, char** argv) {
  if (argc == 4 && !strcmp(argv[1], "every")) {
    std::vector<uint32_t> out(1u << 24);
    const int f = atoi(argv[2]), part = atoi(argv[3]);
    if (f < 0 || f >= kFunctions || part < 0 || part > 15) return 2;
    for (uint32_t i = 0; i < 16; ++i) {
      answers(out.data(), uint32_t(part) << 28 | i << 24, 1u << 24, f, true);
      if (fwrite(out.data(), 4, out.size(), stdout) != out.size()) return 1;
    }
    return 0;
  }
  if (argc > 3 && !strcmp(argv[1], "at")) {
    const int f = atoi(argv[2]);
    if (f < 0 || f >= kFunctions) return 2;
    for (int i = 3; i < argc; ++i) {
      const uint32_t x = uint32_t(strtoul(argv[i], nullptr, 16));
      uint32_t out[256];
      answers(out, x, 256, f, true);
#if defined(ACCURATE_13_5) && !defined(WITH_DEVICE)
      printf("%08X %08X\n", out[0], emu::bits<uint32_t>(other(f, emu::bits<float>(x))));
#else
      printf("%08X\n", out[0]);
#endif
    }
    return 0;
  }
  const bool library = argc == 2 && !strcmp(argv[1], "host");
#if defined(ACCURATE_13_5) && !defined(WITH_DEVICE)
  const bool others = argc == 2 && !strcmp(argv[1], "other");
#else
  const bool others = false;
#endif
  if (!library && !others && (argc != 2 || strcmp(argv[1], "sample"))) return 2;
#if defined(SEVERAL) && !defined(WITH_DEVICE)
  if (!extremes()) return 1;
#endif
  std::vector<uint32_t> out(kSample);
  for (int f = 0; f < kFunctions; ++f) {
#ifndef WITH_DEVICE
    if (library) {
      for (uint32_t i = 0; i < kSample; ++i) {
        const Words in = sample(i, f);
        out[i] = emu::bits<uint32_t>(emu::result(host(f, emu::bits<float>(in.x), emu::bits<float>(in.y))));
      }
    } else
#ifdef ACCURATE_13_5
    if (others) {
      for (uint32_t i = 0; i < kSample; ++i) out[i] = emu::bits<uint32_t>(other(f, emu::bits<float>(sample(i, f).x)));
    } else
#endif
#endif
      answers(out.data(), 0, kSample, f, false);
    puts(kNames[f]);
    if (fwrite(out.data(), 4, kSample, stdout) != kSample) return 1;
  }
}
