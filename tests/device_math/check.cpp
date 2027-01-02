// SPDX-License-Identifier: Apache-2.0
// device_math sample           each set in turn: its name, the number of bytes, and the answers of its sample
// device_math all SET PART     of the 16 equal parts of all inputs of a set the answers of one
// device_math host             as sample, with the C library, plain arithmetic or the bare exponent field in the functions' place: check.py has to refuse each set
// device_math named            values that CUDA's description or arithmetic gives, by name
// With device.cu (see README.md) the answers are the GPU's.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include <complex>
#include <vector>
#include "cases.h"

static const char* const kNames[] = {SET_NAMES};
#ifdef WITH_DEVICE
void answers(int set, uint32_t* out, uint32_t from, uint32_t count, bool all);
#else
static float naive(int n, const float* p) { float s = 0; for (int i = 0; i < n; ++i) s += p[i] * p[i]; return sqrtf(s); }
static uint32_t number_bits(float x) { uint32_t w; memcpy(&w, &x, 4); return w; }
namespace host {
static float normf(int n, const float* p) { return naive(n, p); }
static float rnormf(int n, const float* p) { return 1.0f / naive(n, p); }
static float powif(float x, int n) { return powf(x, float(n)); }
static float jnf(int n, float x) { return ::jnf(n < -1000 ? -1000 : n, x); }  // the C library's takes time in proportion to |n|
static int ilogbf(float x) { return int(number_bits(x) >> 23 & 255) - 127; }  // on x86 the C library's gives what a GB10 does
static float ynf(int n, float x) { return ::ynf(n < -1000 ? -1000 : n, x); }
static bool answer(int set, uint32_t i, uint32_t* out) {
  ANSWER(set, i, false, out, float f[norm_cases::kMax]; memcpy(f, p, sizeof f))
  return same || true;
}
}  // namespace host
struct Before { int v; };
struct Members {  // a program's own class, from before the header
  float v;
  float abs() const { return v * 3; }
  float abs(float by) const { return v * by; }
  static int abs(int k) { return k + 1; }
};
struct Data { int abs; };
template <class T> static auto member(const T& x) { return x.abs(); }
constexpr Before abs(Before x) { return {x.v < 0 ? -x.v : x.v}; }
#include "device_math.h"
#ifndef TOOLKIT
#define TOOLKIT 13050
#endif
#if TOOLKIT != CUDA_EMU_MATH_TOOLKIT
#error "the names of the header are the functions of TOOLKIT: CUDA_EMU_MATH_TOOLKIT=13000 for 13.0"
#endif
static void answers(int set, uint32_t* out, uint32_t from, uint32_t count, bool every) {
  for (uint32_t k = 0; k < count; ++k, out += kWords[set]) {
    ANSWER(set, from + k, every, out, float f[norm_cases::kMax]; memcpy(f, p, sizeof f))
    if (!same) fprintf(stderr, "a long function and its long long one differ, or two names of abs\n"), exit(4);
  }
}
#define SAME(e, T) std::is_same<decltype(e), T>::value
static_assert(SAME(&normf, float (*)(int, const float*)) && SAME(&jnf, float (*)(int, float)) && SAME(&powif, float (*)(float, int)) && SAME(&ilogbf, int (*)(float)) && SAME(&fabsf, float (*)(float)), "the types");
static_assert(SAME(&lroundf, long (*)(float)) && SAME(&llroundf, long long (*)(float)) && SAME(&lrintf, long (*)(float)) && SAME(&llrintf, long long (*)(float)), "the types");
static_assert(SAME(ilogb(1.0f), int) && SAME(std::lround(1.0f), long) && SAME(llrint(1.0), long long) && SAME(std::fabs(1.0f), float) && SAME(fabs(1), double) && SAME(jn(2, 1.0f), float) && SAME(yn(2, 1.0), double), "the overloads");
struct Own { int v; };
constexpr Own abs(Own x) { return {x.v < 0 ? -x.v : x.v}; }
static_assert(SAME(abs(1.0f), float) && SAME(std::abs(1.0f), float) && SAME(::abs(1.0), double) && SAME(abs(1.0l), long double) && SAME(abs(-1), int) && SAME(std::abs(-1l), long) && SAME(abs(-1ll), long long) && SAME(abs(short(1)), int) && SAME(std::abs(std::complex<float>()), float), "abs");
static_assert(noexcept(abs(1.0f)) && abs(-2.5f) == 2.5f && std::abs(-3) == 3 && abs(-0.5) == 0.5 && abs(Own{-5}).v == 5 && abs(Before{-6}).v == 6, "abs in constant expressions, and of a program's own types");
static float (*const kAbs)(float) = std::abs;
struct After : Members { double abs() const { return Members::abs() + 1; } };  // and one from behind it
#ifdef abs
#error "abs is a macro"
#endif
static int named() {
  const float inf = __builtin_inff(), nan = number(0x7F800001), low = number(1);
  const float a[] = {3, -4}, b[] = {nan, inf}, c[] = {-0.0f, 0}, d[] = {nan, 1}, e[] = {0x1.fffffep127f, 0x1.fffffep127f};
  const long long least = -9223372036854775807ll - 1;
  constexpr bool ftz = emu::fast_math::kFtz;
  int bad = 0, n = 0;
#define IS(e, want) ++n; if (!(e == want)) ++bad, printf("%s is not %s\n", #e, #want)
#define NAN_IS(e) IS(code(e), 0x7FFFFFFFu)
  IS(normf(2, a), 5); IS(normf(2, b), inf); IS(rnormf(2, b), 0); IS(code(normf(2, c)), 0u); IS(rnormf(2, c), inf); NAN_IS(normf(2, d)); NAN_IS(rnormf(2, d)); IS(normf(2, e), inf); IS(normf(0, a), 3);
  NAN_IS(jnf(-1, 1.0f)); NAN_IS(ynf(-1, 1.0f)); IS(jnf(3, inf), 0); IS(ynf(3, inf), 0); IS(ynf(3, 0.0f), -inf); NAN_IS(ynf(3, -1.0f)); NAN_IS(jnf(3, nan));
#if TOOLKIT == 13050
  IS(code(jnf(2, 0.0f)), 0u); IS(code(jnf(3, -0.0f)), 0x80000000u);
#else
  NAN_IS(jnf(2, 0.0f)); NAN_IS(jnf(3, -0.0f));
#endif
  IS(powif(nan, 0), 1); IS(powif(-0.0f, -3), -inf); IS(powif(-0.0f, -2147483647 - 1), inf); IS(powif(2, -128), 0); IS(powif(-1, -2147483647), -1); IS(powif(2, 127), 0x1p127f); IS(powif(2, 128), inf); NAN_IS(powif(nan, 1));
  IS(ilogbf(0.0f), -2147483647 - 1); IS(ilogbf(nan), -2147483647 - 1); IS(ilogbf(-inf), 2147483647); IS(ilogbf(low), (ftz ? -2147483647 - 1 : -149)); IS(ilogbf(0.99f), -1);
  IS(lroundf(2.5f), 3); IS(lroundf(-0.5f), -1); IS(lroundf(0x1.fffffep-2f), 0); IS(lrintf(2.5f), 2); IS(lrintf(3.5f), 4); IS(lrintf(-0.5f), 0); IS(llroundf(nan), least); IS(llrintf(-nan), least); IS(lrintf(inf), 9223372036854775807ll); IS(lroundf(-0x1p63f), least);
  NAN_IS(fabsf(-nan)); IS(code(fabsf(-0.0f)), 0u); IS(code(fabsf(-low)), (ftz ? 0u : 1u)); IS(fabsf(-inf), inf);
  NAN_IS(abs(-nan)); NAN_IS(std::abs(number(0xFFC12345))); NAN_IS(kAbs(nan)); IS(code(abs(-0.0f)), 0u); IS(code(::abs(-low)), (ftz ? 0u : 1u)); IS(abs(-inf), inf); IS(abs(-2147483647), 2147483647); IS(std::abs(-2147483649l), 2147483649l); IS(std::abs(std::complex<float>(3, -4)), 5);
  const Members m{-2};
  const Members* const p = &m;
  float (Members::*const f)() const = &Members::abs;
  IS(m.abs(), -6); IS(p->abs(), -6); IS(m.abs(-4.0f), 8); IS(Members::abs(4), 5); IS((m.*f)(), -6); IS(member(m), -6); IS(After{{-2}}.abs(), -5); IS(Data{7}.abs, 7);
  printf("%d named values, %d wrong\n", n, bad);
  return bad != 0;
}
#endif

static bool write(const std::vector<uint32_t>& out, size_t words) { return fwrite(out.data(), 4, words, stdout) == words; }
int main(int argc, char** argv) {
  if (argc == 4 && !strcmp(argv[1], "all")) {
    const int set = atoi(argv[2]), part = atoi(argv[3]);
    if (set < 0 || set >= kSets || part < 0 || part > 15) return 2;
    const uint64_t size = kAll[set] / 16;
    const uint32_t step = size < 1u << 24 ? uint32_t(size) : 1u << 24;
    std::vector<uint32_t> out(size_t(step) * kWords[set]);
    for (uint64_t at = 0; at < size; at += step) {
      answers(set, out.data(), uint32_t(part * size + at), step, true);
      if (!write(out, out.size())) return 1;
    }
    return 0;
  }
#ifndef WITH_DEVICE
  if (argc == 2 && !strcmp(argv[1], "named")) return named();
  const bool library = argc == 2 && !strcmp(argv[1], "host");
#else
  const bool library = false;
#endif
  if (!library && (argc != 2 || strcmp(argv[1], "sample"))) return 2;
  for (int set = 0; set < kSets; ++set) {
    const uint32_t count = kSample[set];
    std::vector<uint32_t> out(size_t(count) * kWords[set]);
#ifndef WITH_DEVICE
    if (library) for (uint32_t i = 0; i < count; ++i) host::answer(set, i, &out[size_t(i) * kWords[set]]);
#endif
    if (!library) answers(set, out.data(), 0, count, false);
    printf("%s %zu\n", kNames[set], out.size() * 4);
    if (!write(out, out.size())) return 1;
  }
}
