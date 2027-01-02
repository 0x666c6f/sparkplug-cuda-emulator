// SPDX-License-Identifier: Apache-2.0
// Facilities of libcu++ as a kernel uses them. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU, both with the libcu++ of the toolkit.
// A case makes one number of 64 bits from four random ones. An answer with several parts goes through `mix`, so that each bit of each part counts.
#pragma once
#include <cuda/atomic>
#include <cuda/bit>
#include <cuda/cmath>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory>
#include <cuda/numeric>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/atomic>
#include <cuda/std/bit>
#include <cuda/std/bitset>
#include <cuda/std/charconv>
#include <cuda/std/chrono>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/cstdlib>
#include <cuda/std/cstring>
#include <cuda/std/expected>
#include <cuda/std/functional>
#include <cuda/std/inplace_vector>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/std/mdspan>
#include <cuda/std/numeric>
#include <cuda/std/optional>
#include <cuda/std/random>
#include <cuda/std/ranges>
#include <cuda/std/ratio>
#include <cuda/std/span>
#include <cuda/std/string_view>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/std/variant>
#include <cuda/type_traits>
#include <cuda/utility>

#define HD __host__ __device__ inline
namespace cs = cuda::std;
typedef uint64_t u64;
typedef uint32_t u32;

struct Input { u64 a, b, c, d; };
inline u64 mixed(u64 x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Random words, of which some are zero, all ones, the ends of the signed types or small.
inline Input input(u32 i) {
  u64 w[4];
  for (u32 k = 0; k < 4; ++k) {
    const u64 r = mixed(8ull * i + k), kind = mixed(8ull * i + k + 4) % 16;
    const u64 edge[8] = {0, ~0ull, 0x8000000080000000ull, 0x7FFFFFFF7FFFFFFFull, 1, 0x8000000000000000ull, r & 0xFF, r & 0xFFFF};
    w[k] = kind < 8 ? edge[kind] : r;
  }
  return {w[0], w[1], w[2], w[3]};
}

HD u64 mix(u64 h, u64 v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 29);
}
HD u64 mix(u64 h, float v) { return mix(h, u64(cs::bit_cast<u32>(v))); }
HD u64 mix(u64 h, double v) { return mix(h, cs::bit_cast<u64>(v)); }
HD float small(u64 v) { return float(int(v & 0x7FFF) - 0x4000) * 0.125f; }  // sums and products of a few of them are exact or rounded once
struct Eight { int v[8]; };
HD Eight eight(const Input& in) {
  Eight r;
  const u64 w[4] = {in.a, in.b, in.c, in.d};
  for (int i = 0; i < 8; ++i) r.v[i] = int(u32(w[i / 2] >> (32 * (i % 2)))) >> (i * 3);
  return r;
}
template <class It> HD u64 all(It first, It last, u64 h = 1) {
  for (; first != last; ++first) h = mix(h, u64(*first));
  return h;
}
struct Odd { HD bool operator()(int v) const { return v & 1; } };
struct Twice { HD int operator()(int v) const { return int(2u * u32(v)); } };

#define CASES \
  X(bit_counts) X(bit_rotate) X(bit_powers) X(bit_bytes) X(bit_cuda) X(bitset_) X(limits_) X(cast_) X(array_) X(span_) X(mdspan_) X(mdspan_left) X(submdspan_) X(tuple_) X(pair_) \
  X(optional_) X(expected_) X(variant_) X(inplace_vector_) X(string_view_) X(cstring_) X(charconv_to) X(charconv_from) X(chrono_) X(calendar_) X(ratio_) X(complex_) X(complex_double) \
  X(cmath_exact) X(cmath_classes) X(cuda_cmath) X(cuda_mul_hi) X(numeric_) X(numeric_gcd) X(numeric_saturating) X(cuda_overflow) X(cuda_saturating) X(cuda_narrow) X(cuda_fast_mod) \
  X(sort_) X(merge_) X(search_) X(partition_) X(set_union_) X(set_intersection_) X(set_difference_) X(minmax_) X(copy_) X(permute_) X(functional_) X(cuda_minmax) X(iterators_) X(cuda_iterators) X(zip_) X(ranges_) \
  X(minstd_) X(philox_) X(uniform_int) X(atomic_) X(atomic_ref_) X(atomic_float) X(memory_) X(static_for_) X(traits_) X(cstdlib_)

#define CASE(name) struct Case_##name { HD static u64 answer(const Input& in); }; HD u64 Case_##name::answer(const Input& in)

CASE(bit_counts) {
  const u32 x = u32(in.a);
  return mix(mix(mix(mix(mix(1, u64(cs::popcount(in.a))), u64(cs::countl_zero(x))), u64(cs::countr_zero(in.b))), u64(cs::countl_one(uint16_t(in.c)))), u64(cs::countr_one(uint8_t(in.d))) | u64(cs::has_single_bit(x)) << 32);
}
CASE(bit_rotate) { return mix(mix(cs::rotl(in.a, int(in.b % 200) - 100), u64(cs::rotr(u32(in.c), int(in.d % 100) - 50))), u64(cs::rotl(uint8_t(in.c), int(in.b % 30) - 15))); }
CASE(bit_powers) { return mix(mix(cs::bit_ceil(in.a >> 1), cs::bit_floor(in.b)), u64(cs::bit_width(u32(in.c))) | u64(cs::bit_ceil(u32(in.d) >> 1)) << 32); }
CASE(bit_bytes) { return mix(mix(cs::byteswap(in.a), u64(cs::byteswap(u32(in.b)))), u64(cs::byteswap(uint16_t(in.c))) | u64(cs::endian::native == cs::endian::little) << 32); }
CASE(bit_cuda) {
  const int start = int(in.c % 32), width = 1 + int(in.d % (32 - start));
  return mix(mix(mix(cuda::bit_reverse(in.a), u64(cuda::bit_reverse(uint8_t(in.b)))), u64(cuda::bitfield_insert(u32(in.a), u32(in.b), start, width))), u64(cuda::bitfield_extract(u32(in.b), start, width)) | u64(cuda::bitmask<u32>(start, width)) << 32);
}
CASE(bitset_) {
  cs::bitset<100> s(in.a), t(in.b);
  s <<= in.c % 90;
  s ^= t;
  s.flip(in.d % 100);
  return mix(mix(s.count(), u64(s.any()) | u64(s.none()) << 1 | u64(s.test(in.a % 100)) << 2 | u64((s & t) == t) << 3), (s >> 40).count());
}
CASE(limits_) {
  typedef cs::numeric_limits<float> F;
  typedef cs::numeric_limits<double> D;
  return mix(mix(mix(mix(mix(mix(in.a, F::max()), F::denorm_min()), D::epsilon()), D::lowest()), u64(cs::numeric_limits<long long>::min())), u64(F::digits10 * 100 + D::max_exponent + cs::numeric_limits<unsigned char>::digits));
}
CASE(cast_) { return mix(cs::bit_cast<cs::array<uint16_t, 4>>(in.a)[in.b % 4], u64(cs::to_underlying(cs::byte(in.c)) | cs::to_integer<u32>(cs::byte(in.d) << 1) << 8)); }
CASE(array_) {
  cs::array<int, 8> v{};
  const Eight e = eight(in);
  for (size_t i = 0; i < v.size(); ++i) v[7 - i] = e.v[i];
  cs::array<int, 8> w = v;
  w[in.a % 8] ^= 1;
  return mix(all(v.begin(), v.end()), u64(v == w) | u64(v < w) << 1 | u64(u32(cs::get<3>(v))) << 32);
}
CASE(span_) {
  Eight e = eight(in);
  cs::span<int> s(e.v, 8);
  cs::span<int, 3> t = s.subspan<2, 3>();
  const auto u = s.last(1 + in.b % 8);
  t[in.a % 3] = 7;
  return mix(all(u.begin(), u.end()), u64(u32(s.first(5).back())) | u64(s.size_bytes()) << 32);
}
CASE(mdspan_) {
  Eight e = eight(in);
  cs::mdspan<int, cs::extents<int, 2, cs::dynamic_extent>> m(e.v, 4);
  m(1, in.a % 4) = 5;
  return mix(mix(all(e.v, e.v + 8), u64(u32(m(in.b % 2, in.c % 4)))), u64(m.extent(1) * 10 + m.stride(0)) | u64(m.is_exhaustive()) << 32);
}
CASE(mdspan_left) {
  Eight e = eight(in);
  cs::mdspan<int, cs::dextents<int, 3>, cs::layout_left> m(e.v, 2, 2, 2);
  const cs::array<int, 2> strides{3, 1};
  cs::mdspan<int, cs::extents<int, 2, 3>, cs::layout_stride> n(e.v, cs::layout_stride::mapping<cs::extents<int, 2, 3>>(cs::extents<int, 2, 3>(), strides));
  return mix(u64(u32(m(in.a % 2, in.b % 2, in.c % 2))), u64(u32(n(in.a % 2, in.d % 3))));
}
CASE(submdspan_) {
  Eight e = eight(in);
  cs::mdspan<int, cs::extents<int, 2, 4>> m(e.v);
  auto row = cs::submdspan(m, int(in.a % 2), cs::full_extent);
  auto part = cs::submdspan(m, cs::full_extent, cs::pair<int, int>(1, 3));
  return mix(u64(u32(row(in.b % 4))), u64(u32(part(in.c % 2, in.d % 2))) | u64(part.extent(1)) << 32);
}
struct Add3 { HD u64 operator()(u64 a, u32 b, uint8_t c) const { return a + b * u64(c); } };
CASE(tuple_) {
  auto t = cs::make_tuple(in.a, u32(in.b), uint8_t(in.c));
  auto j = cs::tuple_cat(t, cs::tuple<uint16_t>(uint16_t(in.d)));
  u64 x;
  cs::tie(x, cs::ignore, cs::ignore) = t;
  auto [p, q, r] = t;
  return mix(mix(cs::apply(Add3(), t), cs::get<3>(j) + x), p ^ q ^ r ^ u64(t < cs::make_tuple(in.b, u32(1), uint8_t(2))));
}
CASE(pair_) {
  cs::pair<int, u64> p(int(in.a), in.b), q = cs::make_pair(int(in.c), in.d);
  if (q < p) cs::swap(p, q);
  return mix(u64(u32(p.first)), p.second + q.second);
}
struct Even { HD cs::optional<int> operator()(int v) const { return v % 2 ? cs::nullopt : cs::optional<int>(v / 2); } };
CASE(optional_) {
  cs::optional<int> o = Even()(int(in.a)), n;
  const auto t = o.and_then(Even()).transform(Twice());
  n.emplace(int(in.b));
  if (in.c & 1) n.reset();
  return mix(mix(u64(u32(o.value_or(-3))), u64(u32(t.value_or(-5)))), u64(o.has_value()) | u64(n < o) << 1 | u64(n == cs::nullopt) << 2);
}
struct Halve { HD cs::expected<int, u32> operator()(int v) const { return v % 2 ? cs::expected<int, u32>(cs::unexpected<u32>(u32(v) ^ 0xF0F0F0F0u)) : cs::expected<int, u32>(v / 2); } };
CASE(expected_) {
  const auto e = Halve()(int(in.a)), f = e.and_then(Halve());
  return mix(u64(e.has_value() ? u32(*e) : e.error()), u64(f ? u32(f.value()) : f.error()) | u64(u32(f.value_or(9))) << 32);
}
struct Visit {
  HD u64 operator()(int v) const { return u64(u32(v)) + 1; }
  HD u64 operator()(float v) const { return mix(2, v); }
  HD u64 operator()(u64 v) const { return v * 3; }
};
CASE(variant_) {
  cs::variant<int, float, u64> v;
  if (in.a % 3 == 1) v = small(in.b);
  if (in.a % 3 == 2) v.emplace<2>(in.c);
  const float* f = cs::get_if<float>(&v);
  return mix(mix(cs::visit(Visit(), v), u64(v.index())), u64(f ? *f == small(in.b) : cs::holds_alternative<int>(v)));
}
CASE(inplace_vector_) {
  cs::inplace_vector<int, 12> v;
  const Eight e = eight(in);
  for (int i = 0; i < 8; ++i) v.push_back(e.v[i]);
  v.erase(v.begin() + in.a % 8);
  v.insert(v.begin() + in.b % 7, int(in.c));
  if (in.d & 1) v.pop_back();
  v.resize(10, 3);
  return mix(all(v.begin(), v.end()), v.size() * 100 + v.capacity());
}
CASE(string_view_) {
  const cs::string_view s("a kernel, a kernel and a block");
  const cs::string_view t = s.substr(in.a % 20, in.b % 12);
  return mix(mix(s.find("kernel", in.c % 24), s.rfind('a', in.d % 30)), u64(t.size()) | u64(s.starts_with(t)) << 32 | u64(t < s) << 33 | u64(t.find_first_of(",k") == cs::string_view::npos) << 34);
}
CASE(cstring_) {
  char x[17] = "0123456789abcdef", y[17];
  cs::memcpy(x + in.b % 9, &in.a, 8);
  cs::memset(y, int(in.c), sizeof y);
  cs::memcpy(y, x, 1 + in.d % 16);
  const int order = cs::memcmp(x, y, 16);
  const void* at = cs::memchr(x, 'f', 16);
  // the bytes as unsigned char: a plain char is signed on x86-64 and unsigned on aarch64, and nvcc takes the host's
  const unsigned char *ux = reinterpret_cast<const unsigned char*>(x), *uy = reinterpret_cast<const unsigned char*>(y);
  return mix(mix(all(ux, ux + 16), all(uy, uy + 16)), u64((order > 0) - (order < 0) + 1) | u64(at ? (const char*)at - x : 99) << 8 | u64(cs::strlen("four")) << 32);
}
CASE(charconv_to) {
  char s[72] = {};
  const int base = 2 + int(in.b % 35);
  const auto r = cs::to_chars(s, s + 1 + in.c % 71, (long long)(in.a), base);
  if (r.ec != cs::errc()) return mix(77, u64(r.ptr - s));
  return mix(all(s, r.ptr), u64(r.ptr - s));
}
CASE(charconv_from) {
  const char s[] = "-9223372036854775808 7fffffffz 0012 99999999999999999999";
  const int from = int(in.a % 50), base = 2 + int(in.b % 35);
  long long v = 5;
  u32 w = 6;
  const auto r = cs::from_chars(s + from, s + sizeof s - 1, v, base);
  const auto q = cs::from_chars(s + from, s + sizeof s - 1, w, base);
  return mix(mix(mix(1, u64(v)), u64(w)), u64(r.ptr - s) | u64(r.ec == cs::errc()) << 32 | u64(q.ec == cs::errc::result_out_of_range) << 33);
}
CASE(chrono_) {
  using namespace cs::chrono;
  const milliseconds m((long long)(in.a) >> 20);
  const auto s = floor<seconds>(m);
  const hh_mm_ss<milliseconds> t(milliseconds(in.b % 86400000));
  return mix(mix(mix(1, u64(s.count())), u64(round<minutes>(m).count())), u64(t.hours().count() * 10000 + t.minutes().count() * 100 + t.seconds().count()) | u64(duration<int, cs::ratio<1, 3>>(5) < seconds(2)) << 40);
}
CASE(calendar_) {
  using namespace cs::chrono;
  const sys_days d{days(int(in.a % 200000) - 100000)};
  const year_month_day y(d);
  const year_month_day last = year_month_day_last(y.year(), month_day_last(month(2)));
  return mix(mix(u64(int(y.year()) + 9999), u64(unsigned(y.month()) * 100 + unsigned(y.day()))), u64(weekday(d).c_encoding()) | u64(unsigned(last.day())) << 8 | u64((sys_days(y) == d)) << 32);
}
CASE(ratio_) { typedef cs::ratio_add<cs::ratio<1, 6>, cs::ratio<3, 10>> R; return mix(in.a, u64(R::num * 100 + R::den) + u64(cs::ratio_less_v<R, cs::ratio<1, 2>>)); }
CASE(complex_) {
  const cs::complex<float> x(small(in.a), small(in.a >> 16)), y(small(in.b), small(in.b >> 16));
  const cs::complex<float> s = x + y, p = x * y, q = cs::conj(x) - y * 2.0f;
  return mix(mix(mix(mix(mix(mix(1, s.real()), s.imag()), p.real()), p.imag()), q.real()), cs::norm(y) + float(x == y));
}
CASE(complex_double) {
  const cs::complex<double> x(small(in.a), small(in.b)), y(small(in.c), small(in.d));
  const cs::complex<double> p = x * y - cs::complex<double>(cs::complex<float>(1.0f, -2.0f));
  return mix(mix(mix(1, p.real()), p.imag()), cs::real(x) + cs::imag(y));
}
CASE(cmath_exact) {
  const float x = small(in.a) * 0.37f, y = small(in.b) + 0.5f;
  return mix(mix(mix(mix(mix(mix(mix(1, cs::floor(x)), cs::ceil(x)), cs::trunc(double(x))), cs::round(x)), cs::fabs(x)), cs::copysign(x, y)), cs::fma(x, y, 0.1f)) ^ mix(mix(3, cs::fmin(x, y)), cs::sqrt(cs::fabs(x)));
}
CASE(cmath_classes) {
  const float f = cs::bit_cast<float>(u32(in.a));
  const double d = cs::bit_cast<double>(in.b);
  int e = 0;
  const float m = cs::frexp(f == f ? f : 1.5f, &e);
  return mix(mix(mix(1, m), u64(u32(cs::isinf(f) ? 0 : e))), u64(cs::isnan(f)) | u64(cs::isinf(d)) << 1 | u64(cs::isfinite(f)) << 2 | u64(cs::signbit(d)) << 3 | u64(cs::isnormal(f)) << 4 | u64(cs::fpclassify(d) == FP_SUBNORMAL) << 5 | u64(cs::isunordered(f, d)) << 6);
}
CASE(cuda_cmath) {
  const u32 a = u32(in.a) | 1, b = u32(in.b % 1000) + 1;
  return mix(mix(mix(mix(1, u64(cuda::ilog2(a)) | u64(cuda::ilog10(a)) << 32), u64(cuda::isqrt(in.c >> 1))), u64(cuda::ceil_div(a >> 8, b)) | u64(cuda::round_up(a >> 8, b)) << 32), u64(cuda::is_power_of_two(b)) | u64(cuda::next_power_of_two(b)) << 32) ^ u64(cuda::uabs(int(in.d)));
}
CASE(cuda_mul_hi) { return mix(mix(cuda::mul_hi(in.a, in.b), u64(cuda::mul_hi((long long)(in.c), (long long)(in.d)))), u64(cuda::mul_hi(u32(in.a), u32(in.b))) | u64(u32(cuda::mul_hi(int(in.c), int(in.d)))) << 32); }
CASE(numeric_) {
  const Eight e = eight(in);
  u32 u[8], s[8];
  for (int i = 0; i < 8; ++i) u[i] = u32(e.v[i]);
  const u32 r = cs::reduce(u, u + 8, 7u), t = cs::transform_reduce(u, u + 8, u, 1u), i = cs::inner_product(u, u + 4, u + 4, 0u);
  cs::exclusive_scan(u, u + 8, s, 3u);
  u64 h = all(s, s + 8, r);
  cs::inclusive_scan(u, u + 8, s);
  h = all(s, s + 8, h);
  cs::adjacent_difference(u, u + 8, s);
  h = all(s, s + 8, h);
  cs::iota(s, s + 8, t);
  return all(s, s + 8, h ^ i);
}
CASE(numeric_gcd) { return mix(mix(cs::gcd(in.a, in.b), u64(cs::lcm(u32(in.c % 5000), u32(in.d % 5000)))), u64(u32(cs::midpoint(int(in.a), int(in.b)))) | u64(cs::bit_cast<u32>(cs::midpoint(small(in.c), small(in.d)))) << 32); }
CASE(numeric_saturating) { return mix(mix(u64(u32(cs::saturating_add(int(in.a), int(in.b)))), cs::saturating_sub(in.c, in.d)), u64(uint8_t(cs::saturating_cast<signed char>(int(in.a)))) | u64(cs::saturating_mul(uint16_t(in.c), uint16_t(in.d))) << 32); }
// Not here: a sum of an unsigned and a negative number as an int, where the GPU and the host path of the same libcu++ differ (README.md).
CASE(cuda_overflow) {
  const auto s = cuda::add_overflow<int>(int(in.a), int(in.b));
  const auto d = cuda::sub_overflow<u64>(in.a, in.b);
  const auto m = cuda::mul_overflow<int>(int(in.c), int(in.d));
  int v;
  const bool o = cuda::add_overflow(v, int(in.c), int(in.d));
  return mix(mix(mix(u64(u32(s.value)), d.value), u64(u32(m.value)) | u64(u32(v)) << 32), u64(s.overflow) | u64(d.overflow) << 1 | u64(m.overflow) << 2 | u64(o) << 3);
}
CASE(cuda_saturating) {
  const auto s = cuda::saturating_add_overflow(int(in.a), int(in.b));
  const auto m = cuda::saturating_mul_overflow(int(in.c), int(in.d));
  return mix(u64(u32(s.value)) | u64(s.overflow) << 40, u64(u32(m.value)) | u64(m.overflow) << 40);
}
CASE(cuda_narrow) {
  const auto c = cuda::overflow_cast<short>((long long)(in.a));
  return mix(u64(uint16_t(c.value)) | u64(c.overflow) << 32, u64(cuda::narrow<uint8_t>(int(in.b & 0xFF))) | u64(cs::in_range<int>(in.c)) << 32 | u64(cs::cmp_less(int(in.a), u32(in.d))) << 33);
}
CASE(cuda_fast_mod) {
  const cuda::fast_mod_div<u32> by(u32(in.b % 100000) + 1);
  return u64(u32(in.a) / by) | u64(u32(in.a) % by) << 32;
}
CASE(sort_) {
  Eight e = eight(in), f = e;
  cs::partial_sort(e.v, e.v + 5, e.v + 8);
  cs::make_heap(f.v, f.v + 8);
  cs::sort_heap(f.v, f.v + 8, cs::less<int>());
  return mix(all(e.v, e.v + 5), all(f.v, f.v + 8)) ^ u64(cs::is_sorted(f.v, f.v + 8));
}
CASE(merge_) {
  Eight e = eight(in);
  int out[8];
  cs::partial_sort(e.v, e.v + 4, e.v + 4);
  cs::partial_sort(e.v + 4, e.v + 8, e.v + 8, cs::less<>());
  cs::merge(e.v, e.v + 4, e.v + 4, e.v + 8, out);
  return all(out, out + 8);
}
CASE(search_) {
  Eight e = eight(in);
  cs::partial_sort(e.v, e.v + 8, e.v + 8);
  const int x = e.v[in.a % 8];
  const auto r = cs::equal_range(e.v, e.v + 8, x);
  return mix(u64(cs::lower_bound(e.v, e.v + 8, int(in.b)) - e.v) | u64(r.first - e.v) << 8 | u64(r.second - e.v) << 16 | u64(cs::binary_search(e.v, e.v + 8, int(in.c))) << 24,
             u64(cs::find_if(e.v, e.v + 8, Odd()) - e.v) | u64(cs::count_if(e.v, e.v + 8, Odd())) << 8 | u64(cs::adjacent_find(e.v, e.v + 8) - e.v) << 16 | u64(cs::any_of(e.v, e.v + 8, Odd())) << 24);
}
CASE(partition_) {
  Eight e = eight(in);
  int yes[8] = {}, no[8] = {};
  const auto p = cs::partition_copy(e.v, e.v + 8, yes, no, Odd());
  const u64 h = mix(all(yes, p.first), all(no, p.second));
  int* const end = cs::remove_if(e.v, e.v + 8, Odd());
  return mix(h, all(e.v, end));
}
struct Sets { int x[6], y[6]; };
HD Sets sets(const Input& in) {
  Sets s;
  for (int i = 0; i < 6; ++i) s.x[i] = int(in.a >> (4 * i) & 15), s.y[i] = int(in.b >> (4 * i) & 15);
  cs::partial_sort(s.x, s.x + 6, s.x + 6), cs::partial_sort(s.y, s.y + 6, s.y + 6);
  return s;
}
// The nvcc of CUDA 13.5 crashes where it puts set_union behind the sorting into one function.
__host__ __device__ __attribute__((noinline)) inline int united(const Sets& s, int* out) { return int(cs::set_union(s.x, s.x + 6, s.y, s.y + 6, out) - out); }
CASE(set_union_) {
  const Sets s = sets(in);
  int out[12];
  const int n = united(s, out);
  return all(out, out + n);
}
CASE(set_intersection_) {
  const Sets s = sets(in);
  int out[12];
  return all(out, cs::set_intersection(s.x, s.x + 6, s.y, s.y + 6, out));
}
CASE(set_difference_) {
  const Sets s = sets(in);
  int out[12];
  const u64 h = all(out, cs::set_difference(s.x, s.x + 6, s.y, s.y + 6, out));
  return all(out, cs::unique_copy(s.x, s.x + 6, out), h) ^ u64(cs::includes(s.x, s.x + 6, s.y, s.y + 2));
}
CASE(minmax_) {
  const Eight e = eight(in);
  const auto m = cs::minmax_element(e.v, e.v + 8);
  return mix(u64(m.first - e.v) | u64(m.second - e.v) << 8 | u64(cs::max_element(e.v, e.v + 8) - e.v) << 16, u64(u32(cs::clamp(int(in.a), -100, 5000))) | u64(u32(cs::max({e.v[0], e.v[1], e.v[2]}))) << 32);
}
CASE(copy_) {
  const Eight e = eight(in);
  int out[8] = {};
  cs::copy_if(e.v, e.v + 8, out, Odd());
  cs::reverse(out, out + 8);
  cs::transform(e.v, e.v + 4, out, Twice());
  cs::fill_n(out + in.a % 6, 2, 11);
  cs::replace(out, out + 8, 0, 4);
  return mix(all(out, out + 8), u64(cs::equal(e.v, e.v + 8, out)) | u64(cs::mismatch(e.v, e.v + 8, out).first - e.v) << 8 | u64(cs::lexicographical_compare(e.v, e.v + 8, out, out + 8)) << 16);
}
CASE(permute_) {
  Eight e = eight(in);
  cs::rotate(e.v, e.v + in.a % 8, e.v + 8);
  const bool n = cs::next_permutation(e.v, e.v + 8), p = cs::prev_permutation(e.v, e.v + 5);
  cs::swap_ranges(e.v, e.v + 2, e.v + 6);
  cs::shift_left(e.v, e.v + 4, 1);
  return mix(all(e.v, e.v + 8), u64(n) | u64(p) << 1);
}
HD int minus(int a, int b) { return int(u32(a) - u32(b)); }
CASE(functional_) {
  const auto f = cs::bind_front(cs::minus<>(), in.a);
  const cs::reference_wrapper<const u64> r = cs::cref(in.b);
  return mix(mix(f(in.c), cs::invoke(cs::bit_xor<>(), r.get(), in.d)), u64(u32(cs::invoke(minus, int(in.a), int(in.b)))) | u64(cs::not_fn(Odd())(int(in.c))) << 32);
}
CASE(cuda_minmax) { return mix(mix(cuda::maximum<u64>()(in.a, in.b), u64(u32(cuda::minimum<>()(int(in.c), int(in.d))))), cuda::maximum<float>()(small(in.a), small(in.b))); }
CASE(iterators_) {
  Eight e = eight(in);
  int out[8] = {};
  cs::copy(cs::make_reverse_iterator(e.v + 8), cs::make_reverse_iterator(e.v), out);
  return mix(all(out, out + 8), u64(cs::distance(e.v, cs::next(e.v, in.a % 8))) | u64(cs::size(out)) << 8 | u64(u32(*cs::prev(cs::end(out)))) << 32);
}
CASE(cuda_iterators) {
  Eight e = eight(in);
  const auto t = cuda::make_transform_iterator(cuda::make_counting_iterator(int(in.a % 1000)), Twice());
  const auto s = cuda::make_strided_iterator(e.v, 3);
  const auto p = cuda::make_permutation_iterator(e.v, cuda::make_counting_iterator(int(in.b % 4)));
  return mix(mix(all(t, t + 5), all(s, s + 3)), u64(u32(p[in.c % 4])) | u64(*(cuda::make_constant_iterator(9) + 4)) << 32);
}
CASE(zip_) {
  Eight e = eight(in);
  const auto z = cuda::make_zip_iterator(e.v, cuda::make_counting_iterator(u64(3)));
  u64 h = 1;
  for (int i = 0; i < 4; ++i) h = mix(h, u64(u32(cs::get<0>(z[i]))) * cs::get<1>(z[i]));
  return h;
}
CASE(ranges_) {
  Eight e = eight(in);
  const auto r = cs::ranges::subrange(e.v + in.a % 4, e.v + 8);
  u64 h = r.size();
  for (int v : r) h = mix(h, u64(u32(v)));
  for (int v : cs::views::iota(2, 6)) h = mix(h, u64(v));
  return h;
}
CASE(minstd_) {
  cs::minstd_rand g(u32(in.a));
  g.discard(in.b % 100);
  return mix(g(), g());
}
CASE(philox_) {
  cs::philox4x32 g(u32(in.a));
  g.discard(in.b % 1000);
  u64 h = g();
  for (int i = 0; i < 6; ++i) h = mix(h, u64(g()));
  return h;
}
CASE(uniform_int) {
  cs::philox4x64 g(in.a);
  cs::uniform_int_distribution<int> d(-int(in.b % 1000), int(in.c % 100000));
  u64 h = 1;
  for (int i = 0; i < 4; ++i) h = mix(h, u64(u32(d(g))));
  return h;
}
CASE(atomic_) {
  cs::atomic<u32> a(u32(in.a));
  cuda::atomic<u64, cuda::thread_scope_block> b(in.b);
  const u32 was = a.fetch_add(u32(in.c), cs::memory_order_relaxed);
  u32 want = u32(in.d);
  const bool done = a.compare_exchange_strong(want, 5u);
  const u64 top = b.fetch_max(in.c), old = b.exchange(in.d);
  return mix(mix(mix(u64(was) | u64(want) << 32, u64(a.load()) | u64(done) << 32), top), old ^ (b.fetch_xor(in.a) + b.load()));
}
CASE(atomic_ref_) {
  u32 w = u32(in.a);
  int v = int(in.b);
  cuda::atomic_ref<u32, cuda::thread_scope_device> r(w);
  cs::atomic_ref<int> s(v);
  const u32 x = r.fetch_or(u32(in.c)) ^ r.fetch_and(u32(in.d));
  const int y = s.fetch_add(int(in.d & 0xFFFF)) ^ int(cuda::atomic_ref<int, cuda::thread_scope_system>(v).fetch_min(int(in.d)));
  ++r;
  s -= 3;
  return mix(u64(x) | u64(u32(y)) << 32, u64(w) | u64(u32(v)) << 32);
}
CASE(atomic_float) {
  cs::atomic<float> a(small(in.a));
  const float was = a.fetch_add(small(in.b)), then = a.fetch_sub(small(in.c));
  return mix(mix(mix(1, was), then), a.load());
}
CASE(memory_) {
  alignas(64) char s[128] = {};
  char* p = s + in.a % 60;
  void* q = p;
  size_t room = 60;
  void* r = cs::align(16, 8, q, room);
  return mix(u64(cuda::align_up(p, 16) - s) | u64(cuda::align_down(p, 8) - s) << 8 | u64(cuda::is_aligned(p, 4)) << 16, u64(r ? (char*)r - s : 200) | u64(room) << 32);
}
struct Sum {
  u64& h;
  template <class I> HD void operator()(I) const { h = mix(h, u64(I::value) * 7); }
};
CASE(static_for_) {
  u64 h = in.a;
  cuda::static_for<5>(Sum{h});
  return h;
}
CASE(traits_) {
  typedef cs::common_type_t<short, u32> C;
  typedef cs::make_signed_t<cs::remove_cvref_t<const u64&>> S;
  return mix(in.a, u64(cs::is_same_v<C, u32>) | u64(cs::is_same_v<S, long>) << 1 | u64(cs::is_trivially_copyable_v<cs::tuple<int, float>>) << 2 | u64(cs::is_invocable_r_v<int, Twice, int>) << 3 | u64(cs::integral<int> && !cs::floating_point<int>) << 4 |
                     u64(cs::conjunction_v<cs::is_empty<Odd>, cs::is_aggregate<Eight>>) << 5 | u64(sizeof(cs::tuple<int, char>) * 100 + sizeof(cs::optional<double>) + alignof(cs::max_align_t)) << 8);
}
CASE(cstdlib_) {
  const int d = int(in.b) == 0 || int(in.b) == -1 ? 3 : int(in.b);
  const auto r = cs::div(int(in.a), d);
  return mix(u64(u32(r.quot)) | u64(u32(r.rem)) << 32, u64(cs::abs((long long)(in.c >> 1) - (long long)(in.d >> 1))));
}
