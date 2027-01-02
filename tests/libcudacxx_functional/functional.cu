// SPDX-License-Identifier: Apache-2.0
// The function objects of <cuda/std/functional> in a kernel: the same source for nvcc and for the emulator.
// functional IN OUT: IN has 1,024 pairs of two 8-byte words for each of 10 types; OUT gets 23 words of 8 bytes for each pair.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>
namespace cs = cuda::std;
using Types = std::tuple<int8_t, uint8_t, int16_t, uint16_t, int32_t, uint32_t, int64_t, uint64_t, float, double>;
template <int I> using Type = std::tuple_element_t<I, Types>;
constexpr int kWords = 23;
static_assert(cs::is_same_v<decltype(cs::plus<int8_t>{}(1, 2)), int8_t> && cs::is_same_v<decltype(cs::plus<>{}(int8_t{1}, 2)), int> && cs::is_same_v<decltype(cs::less<float>{}(1, 2)), bool>);
static_assert(cs::plus<>{}(2, 3) == 5 && cs::not_fn(cs::less<int>{})(1, 2) == false && cs::bind_front(cs::minus<int>{}, 10)(3) == 7 && cs::invoke(cs::multiplies<int>{}, 6, 7) == 42);
template <class R> __host__ __device__ uint64_t word(R r) { uint64_t w = 0; if constexpr (cs::is_same_v<R, bool>) w = r; else memcpy(&w, &r, sizeof r); return w; }
template <class T> __host__ __device__ T value(uint64_t w) { T v; memcpy(&v, &w, sizeof v); return v; }
template <class T> struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const T a = value<T>(in[2 * i]), b = value<T>(in[2 * i + 1]); uint64_t* o = out + kWords * i;
  constexpr bool whole = cs::is_integral_v<T>;
  o[0] = word(cs::plus<T>{}(a, b)); o[1] = word(cs::minus<T>{}(a, b)); o[2] = word(cs::multiplies<T>{}(a, b));
  if constexpr (whole) { o[3] = b ? word(cs::divides<T>{}(a, b)) : 0xD1D1u; o[4] = b ? word(cs::modulus<T>{}(a, b)) : 0xD1D1u; } else { o[3] = word(cs::divides<T>{}(a, b)); o[4] = 0; }
  o[5] = word(cs::negate<T>{}(a));
  o[6] = word(cs::equal_to<T>{}(a, b)); o[7] = word(cs::not_equal_to<T>{}(a, b)); o[8] = word(cs::greater<T>{}(a, b)); o[9] = word(cs::less<T>{}(a, b));
  o[10] = word(cs::greater_equal<T>{}(a, b)); o[11] = word(cs::less_equal<T>{}(a, b));
  o[12] = word(cs::logical_and<T>{}(a, b)); o[13] = word(cs::logical_or<T>{}(a, b)); o[14] = word(cs::logical_not<T>{}(a));
  if constexpr (whole) { o[15] = word(cs::bit_and<T>{}(a, b)); o[16] = word(cs::bit_or<T>{}(a, b)); o[17] = word(cs::bit_xor<T>{}(a, b)); o[18] = word(cs::bit_not<T>{}(a)); }
  else { o[15] = o[16] = o[17] = o[18] = 0; }
  o[19] = word(cs::invoke(cs::plus<>{}, a, b));  // transparent: the type of a + b
  o[20] = word(cs::not_fn(cs::less<T>{})(a, b));
#ifdef FAULT_BIND_ORDER  // binds the second argument in place of the first
  o[21] = word(cs::bind_front(cs::minus<T>{}, b)(a));
#else
  o[21] = word(cs::bind_front(cs::minus<T>{}, a)(b));
#endif
  T c = a; cs::reference_wrapper<T> r = cs::ref(c); r.get() = b;
#ifdef FAULT_COPY  // a copy in place of the reference: the variable keeps a
  T d = c; d = a; c = d;
#endif
  o[22] = word(c);
} };
constexpr uint32_t kThreads = 256, kBlocks = 4, kInputs = kThreads * kBlocks;
struct Run { cuda::stream_ref stream; uint64_t *in, *out; FILE *from, *to;
  template <int C> void one() const {
    std::vector<uint64_t> v(kInputs * kWords); if (std::fread(v.data(), 8, 2 * kInputs, from) != 2 * kInputs || cudaMemcpy(in, v.data(), kInputs * 16, cudaMemcpyHostToDevice)) std::exit(1);
    cudaMemset(out, 0xC3, kInputs * kWords * 8); cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel<Type<C>>{}, (const uint64_t*)in, out); stream.sync();
    if (cudaMemcpy(v.data(), out, kInputs * kWords * 8, cudaMemcpyDeviceToHost) || std::fwrite(v.data(), 8, kInputs * kWords, to) != kInputs * kWords) std::exit(1);
  }
  template <int... C> void all(std::integer_sequence<int, C...>) const { (one<C>(), ...); }
};
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb");
  if (!from || !to || cudaMalloc(&in, kInputs * 16) || cudaMalloc(&out, kInputs * kWords * 8)) return 1;
  Run{stream, in, out, from, to}.all(std::make_integer_sequence<int, 10>{}); return std::fclose(to);
}
