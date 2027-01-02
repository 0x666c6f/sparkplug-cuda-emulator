// SPDX-License-Identifier: Apache-2.0
// cuda::std::gcd and lcm in a kernel: the same source for nvcc and for the emulator.
// gcdlcm IN OUT: IN has 2,048 pairs of 16 bytes for each case, OUT gets 16 bytes for each: 10 types x 10 types x gcd, lcm
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
using U = unsigned __int128; using S = __int128;
using Types = std::tuple<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t, U, S>; template <int I> using Type = std::tuple_element_t<I, Types>;
static_assert(std::is_same_v<decltype(cuda::std::gcd(int8_t{}, int8_t{})), int8_t> && std::is_same_v<decltype(cuda::std::gcd(int8_t{}, uint8_t{})), int> && std::is_same_v<decltype(cuda::std::lcm(int64_t{}, 1u)), int64_t> && std::is_same_v<decltype(cuda::std::lcm(-1, 1u)), unsigned>);
static_assert(cuda::std::gcd(-12, 18) == 6 && cuda::std::gcd(0, -5) == 5 && cuda::std::gcd(0, 0) == 0 && cuda::std::lcm(-4, 6) == 12 && cuda::std::lcm(0, INT32_MIN) == 0);
template <class A, class B, int F> struct Kernel { __device__ void operator()(const U* in, U* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const A a = A(in[2 * i]); const B b = B(in[2 * i + 1]);
  auto r = [&] { if constexpr (F == 0) return cuda::std::gcd(a, b); else return cuda::std::lcm(a, b); }();
#ifdef FAULT_SIGN    // keeps the sign of a negative argument
  if (a < A(0) || b < B(0)) r = decltype(r)(U(0) - U(r));
#endif
  out[i] = U(S(r));
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kInputs = kThreads * kBlocks;
struct Run { cuda::stream_ref stream; U *in, *out; FILE *from, *to;
  template <int C> void one() const {
    std::vector<U> v(kInputs * 2); if (std::fread(v.data(), 16, v.size(), from) != v.size() || cudaMemcpy(in, v.data(), kInputs * 32, cudaMemcpyHostToDevice)) std::exit(1);
    cudaMemset(out, 0xC3, kInputs * 16); cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel<Type<C / 20>, Type<C / 2 % 10>, C % 2>{}, (const U*)in, out); stream.sync();
    if (cudaMemcpy(v.data(), out, kInputs * 16, cudaMemcpyDeviceToHost) || std::fwrite(v.data(), 16, kInputs, to) != kInputs) std::exit(1);
  }
  template <int... C> void all(std::integer_sequence<int, C...>) const { (one<C>(), ...); }
};
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; U *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); if (!from || !to || cudaMalloc(&in, kInputs * 32) || cudaMalloc(&out, kInputs * 16)) return 1;
  Run{stream, in, out, from, to}.all(std::make_integer_sequence<int, 200>{}); return std::fclose(to);
}
