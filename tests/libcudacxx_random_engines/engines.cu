// SPDX-License-Identifier: Apache-2.0
// The four ready random engines of <cuda/std/random> in a kernel: the same source for nvcc and for the emulator.
// engines IN OUT: 512 rows of a seed, a jump and a counter for each engine. A row of the output is 28 words of 64 bits
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/random>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
using cuda::std::minstd_rand; using cuda::std::minstd_rand0; using cuda::std::philox4x32; using cuda::std::philox4x64;
struct In { uint64_t seed, jump, counter[4]; }; struct Out { uint64_t word[28]; };
static_assert(minstd_rand0::min() == 1 && minstd_rand0::max() == 2147483646 && minstd_rand::multiplier == 48271 && philox4x32::min() == 0 && philox4x32::max() == 0xFFFFFFFF && philox4x64::max() == ~0ull && philox4x32::round_count == 10);
static_assert(minstd_rand0::default_seed == 1 && philox4x32::default_seed == 20111115 && philox4x64::word_count == 4);
template <class E> constexpr uint64_t second(uint64_t seed) { E e(static_cast<typename E::result_type>(seed)); e(); return e(); }
static_assert(second<minstd_rand0>(1) == 282475249 && second<minstd_rand>(1) == 182605794);
template <class E> inline constexpr bool kPhilox = false; template <> inline constexpr bool kPhilox<philox4x32> = true; template <> inline constexpr bool kPhilox<philox4x64> = true;
template <class E> struct Kernel { __device__ void operator()(const In* in, Out* out) const {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const In& a = in[i]; uint64_t* w = out[i].word; using R = typename E::result_type;
#ifdef FAULT_SEED        // one more than the seed that was given
  const R seed = R(a.seed + 1);
#else
  const R seed = R(a.seed);
#endif
  E e(seed); for (int k = 0; k < 16; ++k) w[k] = e();                       // 0: the first sixteen
  E f; f.seed(seed); f.discard(a.jump); w[16] = f(); w[17] = f();           // 16: from a jump
  E g(seed); g(); g(); g(); g.discard(a.jump); w[18] = g(); w[19] = g();    // 18: from a jump after three
  E x(seed), y(seed); const int n = int(a.jump % 11u); for (int k = 0; k < n; ++k) x(); y.discard(n); const bool same = x == y; E copy = x; y();
  w[20] = same | (copy == x) << 1 | (x != y) << 2 | (E() == E(E::default_seed)) << 3;   // 20: equal, or not
  if constexpr (kPhilox<E>) { E c(seed); c(); c.set_counter({R(a.counter[0]), R(a.counter[1]), R(a.counter[2]), R(a.counter[3])}); for (int k = 0; k < 6; ++k) w[21 + k] = c(); }   // 21: from a counter
  if (i == 0) { E d; for (int k = 1; k < 10000; ++k) d(); w[27] = d(); }    // 27: the ten thousandth from the default seed
} };
constexpr uint32_t kRows = 512;
struct Run { cuda::stream_ref stream; const In* in; Out* out; FILE* to;
  template <class E> bool one() const {
    cudaMemset(out, 0xC3, kRows * sizeof(Out)); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims(int(kRows / 128))), Kernel<E>{}, in, out); stream.sync();
    std::vector<Out> v(kRows); return !cudaMemcpy(v.data(), out, kRows * sizeof(Out), cudaMemcpyDeviceToHost) && std::fwrite(v.data(), sizeof(Out), kRows, to) == kRows;
  }
};
int main(int argc, char** argv) {
  FILE *from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr, *to = from ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  std::vector<In> v(kRows); cuda::stream stream{cuda::devices[0]}; In* in; Out* out;
  if (std::fread(v.data(), sizeof(In), kRows, from) != kRows || cudaMalloc(&in, kRows * sizeof(In)) || cudaMalloc(&out, kRows * sizeof(Out)) || cudaMemcpy(in, v.data(), kRows * sizeof(In), cudaMemcpyHostToDevice)) return 1;
  const Run r{stream, in, out, to}; return !(r.one<minstd_rand0>() && r.one<minstd_rand>() && r.one<philox4x32>() && r.one<philox4x64>()) || std::fclose(to);
}
