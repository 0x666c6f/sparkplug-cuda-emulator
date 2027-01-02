// cuda::std math of __half and __nv_bfloat16 for every 16-bit input (and fixed second and third operands), on a GB10 or the emulator.
// One line per function and type: name, type, count of answers, FNV-1a 64 of the answers. -DHALF_MATH_DUMP=<name> prints that function's answers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cstdio>
#include <cstring>
#include <vector>

using u16 = unsigned short;
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
// Second operands: specials, the ends of each range and some ordinary numbers, as FP32 words turned into each type on the host
static const unsigned kOther[32] = {0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0x3f000000u, 0x7f800000u, 0xff800000u,
  0x7fc00000u, 0x33800000u, 0x387fc000u, 0x38800000u, 0x477fe000u, 0xc77fe000u, 0x40490000u, 0xc0490000u, 0x42c80000u, 0x3dcc0000u,
  0x40a00000u, 0xc0a00000u, 0x3eaa0000u, 0x3f400000u, 0x41200000u, 0x3a000000u, 0x46000000u, 0xc6000000u, 0x3f802000u, 0x3f7fe000u,
  0x40ffe000u, 0xb3800000u, 0xb87fc000u, 0xc2c80000u};
HD constexpr int exponent(int j) { constexpr int e[12] = {-1000, -40, -25, -15, -1, 0, 1, 2, 15, 16, 30, 1000}; return e[j]; }


template <class T> HD T word(u16 w) { return cuda::std::bit_cast<T>(w); }
template <class T> HD u16 bits(T v) { return cuda::std::bit_cast<u16>(v); }

// One answer row per input word; each case writes `per` 16-bit words (or wider results split into words) for input i.
template <class T> struct Ops {
  static constexpr int unary = 31;
  HD static T u(int k, T x) {
    switch (k) {
      case 0: return cuda::std::acos(x); case 1: return cuda::std::acosh(x); case 2: return cuda::std::asin(x); case 3: return cuda::std::asinh(x);
      case 4: return cuda::std::atan(x); case 5: return cuda::std::atanh(x); case 6: return cuda::std::cbrt(x); case 7: return cuda::std::ceil(x);
      case 8: return cuda::std::cos(x); case 9: return cuda::std::cosh(x); case 10: return cuda::std::erf(x); case 11: return cuda::std::erfc(x);
      case 12: return cuda::std::exp(x); case 13: return cuda::std::exp2(x); case 14: return cuda::std::expm1(x); case 15: return cuda::std::floor(x);
      case 16: return cuda::std::lgamma(x); case 17: return cuda::std::log(x); case 18: return cuda::std::log10(x); case 19: return cuda::std::log1p(x);
      case 20: return cuda::std::log2(x); case 21: return cuda::std::nearbyint(x); case 22: return cuda::std::rint(x); case 23: return cuda::std::round(x);
      case 24: return cuda::std::sin(x); case 25: return cuda::std::sinh(x); case 26: return cuda::std::sqrt(x); case 27: return cuda::std::tan(x);
      case 28: return cuda::std::tanh(x); case 29: return cuda::std::tgamma(x); default: return cuda::std::trunc(x);
    }
  }
};
static const char* kUnary[31] = {"acos", "acosh", "asin", "asinh", "atan", "atanh", "cbrt", "ceil", "cos", "cosh", "erf", "erfc", "exp", "exp2",
  "expm1", "floor", "lgamma", "log", "log10", "log1p", "log2", "nearbyint", "rint", "round", "sin", "sinh", "sqrt", "tan", "tanh", "tgamma", "trunc"};
static const char* kOthers[] = {"lrint", "llrint", "lround", "llround", "frexp", "modf", "ldexp", "scalbn", "scalbln", "atan2", "fdim", "fmod",
  "hypot", "nextafter", "pow", "remainder", "remquo", "fma", "hypot3", "lerp"};
constexpr int kOtherCount = 20;  // nexttoward: not in cuda::std for device code under nvcc 13.5
// words per input for each of the others
static const int kPer[kOtherCount] = {4, 4, 4, 4, 3, 2, 12, 12, 12, 32, 32, 32, 32, 32, 32, 32, 64, 64, 64, 64};

template <class T> HD void other(int k, u16 w, const u16* o, u16* out) {
  const T x = word<T>(w);
  auto put64 = [&](long long v) { for (int j = 0; j < 4; ++j) out[j] = u16(static_cast<unsigned long long>(v) >> (16 * j)); };
  switch (k) {
    case 0: put64(cuda::std::isnan(x) || cuda::std::isinf(x) ? 0 : cuda::std::lrint(x)); return;  // NaN and infinity: CUDA leaves these unspecified
    case 1: put64(cuda::std::isnan(x) || cuda::std::isinf(x) ? 0 : cuda::std::llrint(x)); return;
    case 2: put64(cuda::std::isnan(x) || cuda::std::isinf(x) ? 0 : cuda::std::lround(x)); return;
    case 3: put64(cuda::std::isnan(x) || cuda::std::isinf(x) ? 0 : cuda::std::llround(x)); return;
    case 4: { int e = 0; const T m = cuda::std::frexp(x, &e); out[0] = bits(m); out[1] = u16(e); out[2] = u16(unsigned(e) >> 16); return; }
    case 5: { T ip = word<T>(0); const T f = cuda::std::modf(x, &ip); out[0] = bits(f); out[1] = bits(ip); return; }
    case 6: for (int j = 0; j < 12; ++j) out[j] = bits(cuda::std::ldexp(x, exponent(j))); return;
    case 7: for (int j = 0; j < 12; ++j) out[j] = bits(cuda::std::scalbn(x, exponent(j))); return;
    case 8: for (int j = 0; j < 12; ++j) out[j] = bits(cuda::std::scalbln(x, long(exponent(j)))); return;
    case 9: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::atan2(x, word<T>(o[j]))); return;
    case 10: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::fdim(x, word<T>(o[j]))); return;
    case 11: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::fmod(x, word<T>(o[j]))); return;
    case 12: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::hypot(x, word<T>(o[j]))); return;
    case 13: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::nextafter(x, word<T>(o[j]))); return;
    case 14: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::pow(x, word<T>(o[j]))); return;
    case 15: for (int j = 0; j < 32; ++j) out[j] = bits(cuda::std::remainder(x, word<T>(o[j]))); return;
    case 16: for (int j = 0; j < 32; ++j) { int q = 0; out[2 * j] = bits(cuda::std::remquo(x, word<T>(o[j]), &q)); out[2 * j + 1] = u16(q & 7) | u16(q < 0 ? 0x8000 : 0); } return;
    case 17: for (int j = 0; j < 64; ++j) out[j] = bits(cuda::std::fma(x, word<T>(o[j % 8]), word<T>(o[8 + j / 8]))); return;
    case 18: for (int j = 0; j < 64; ++j) out[j] = bits(cuda::std::hypot(x, word<T>(o[j % 8]), word<T>(o[8 + j / 8]))); return;
    default: for (int j = 0; j < 64; ++j) out[j] = bits(cuda::std::lerp(x, word<T>(o[j % 8]), word<T>(o[16 + j / 8]))); return;
  }
}

#ifdef __CUDACC__
template <class T> __global__ void unary_kernel(u16* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 65536) for (int k = 0; k < 31; ++k) out[k * 65536 + i] = bits(Ops<T>::u(k, word<T>(u16(i))));
}
template <class T> __global__ void other_kernel(int k, int per, const u16* o, u16* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 65536) other<T>(k, u16(i), o, out + size_t(i) * per);
}
#endif

static unsigned long long fnv(const u16* p, size_t n) {
  unsigned long long h = 1469598103934665603ull;
  const unsigned char* c = reinterpret_cast<const unsigned char*>(p);
  for (size_t i = 0; i < 2 * n; ++i) h = (h ^ c[i]) * 1099511628211ull;
  return h;
}
static void report(const char* fn, const char* type, const u16* p, size_t n) {
  std::printf("%s %s %zu %016llx\n", fn, type, n, fnv(p, n));
#ifdef HALF_MATH_DUMP
  if (!std::strcmp(fn, HALF_MATH_DUMP)) for (size_t i = 0; i < n; ++i) std::printf("D %s %s %zu %04x\n", fn, type, i, p[i]);
#endif
}

template <class T> T from_float(float f) {
  if constexpr (cuda::std::is_same_v<T, __half>) return __float2half(f); else return __float2bfloat16(f);
}

template <class T> void run(const char* type) {
  u16 o[32];
  for (int j = 0; j < 32; ++j) { float f; std::memcpy(&f, &kOther[j], 4); o[j] = bits(from_float<T>(f)); }
  std::vector<u16> u(31 * 65536);
#ifdef __CUDACC__
  u16 *du, *dout, *dother; cudaMalloc(&du, u.size() * 2); cudaMalloc(&dout, 65536 * 64 * 2); cudaMalloc(&dother, sizeof o);
  cudaMemcpy(dother, o, sizeof o, cudaMemcpyHostToDevice);
  if constexpr (cuda::std::is_same_v<T, __half>) unary_kernel<__half><<<256, 256>>>(du); else unary_kernel<__nv_bfloat16><<<256, 256>>>(du); cudaMemcpy(u.data(), du, u.size() * 2, cudaMemcpyDeviceToHost);
#else
  for (int i = 0; i < 65536; ++i) for (int k = 0; k < 31; ++k) u[k * 65536 + i] = bits(Ops<T>::u(k, word<T>(u16(i))));
#endif
  for (int k = 0; k < 31; ++k) report(kUnary[k], type, u.data() + size_t(k) * 65536, 65536);
  std::vector<u16> out(65536 * 64);
  for (int k = 0; k < kOtherCount; ++k) {
    const int per = kPer[k];
#ifdef __CUDACC__
    
if constexpr (cuda::std::is_same_v<T, __half>) other_kernel<__half><<<256, 256>>>(k, per, dother, dout); else other_kernel<__nv_bfloat16><<<256, 256>>>(k, per, dother, dout); cudaMemcpy(out.data(), dout, size_t(65536) * per * 2, cudaMemcpyDeviceToHost);
#else
    for (int i = 0; i < 65536; ++i) other<T>(k, u16(i), o, out.data() + size_t(i) * per);
#endif
    report(kOthers[k], type, out.data(), size_t(65536) * per);
  }
#ifdef __CUDACC__
  cudaFree(du); cudaFree(dout); cudaFree(dother);
  if (cudaGetLastError() != cudaSuccess) std::printf("error %s\n", type);
#endif
}

int main() { run<__half>("half"); run<__nv_bfloat16>("bf16"); }
