// SPDX-License-Identifier: Apache-2.0
// thrust::ranlux48 = discard_block_engine<ranlux48_base, 389, 11> and thrust::ranlux48_base = subtract_with_carry_engine<uint64_t, 48, 5, 12>,
// default-constructed (seed 19780503). Thrust seeds each 48-bit element from one word of its linear congruential engine, which is not the
// two words of C++'s std::ranlux48_base, so the words differ from the standard library's from the first on. record() is __host__ __device__;
// main runs it on the host. OUT has 26 words of 64 bits: the first 24 of ranlux48 (the first block boundary is after word 11), word 10000
// of ranlux48_base and word 10000 of ranlux48.
// ranlux48 IN OUT   IN from check.py --inputs names the case, which is fixed here
#include <thrust/random.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
constexpr char kHead[] = "thrust::ranlux48 default seed: 24 words, base word 10000, ranlux48 word 10000\n";
#ifdef FAULT_USED_BLOCK  // 10 of each block of 389 kept, not 11
using Engine = thrust::random::discard_block_engine<thrust::random::ranlux48_base, 389, 10>;
#else
using Engine = thrust::random::ranlux48;
#endif
static_assert(thrust::random::ranlux48::block_size == 389 && thrust::random::ranlux48::used_block == 11, "ranlux48 is discard_block<ranlux48_base, 389, 11>");
__host__ __device__ size_t record(uint64_t* w) {
  Engine e;
  for (int i = 0; i < 24; ++i) w[i] = e();
  thrust::random::ranlux48_base b;
  for (int i = 1; i < 10000; ++i) b();
  w[24] = b();
  Engine r;
  for (int i = 1; i < 10000; ++i) r();
  w[25] = r();
  return 26;
}
int main(int argc, char** argv) {
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {};
  const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  static_assert(sizeof kHead < sizeof head, "the name of the inputs has to fit");
  if (from) std::fclose(from);
  FILE* to = known ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  uint64_t w[26]; const size_t n = record(w);
  return std::fwrite(w, 8, n, to) != n || std::fclose(to);
}
