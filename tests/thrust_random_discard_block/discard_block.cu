// SPDX-License-Identifier: Apache-2.0
// thrust::random::discard_block_engine as thrust::ranlux24 = discard_block_engine<ranlux24_base, 223, 23>, default-constructed (seed 19780503):
// 48 words, which cross the block boundary twice, then one word of the underlying engine through base(). record() is __host__ __device__;
// main runs it on the host, so the same source gives nvcc 13.5's host words and the emulator's. OUT has 49 words of 64 bits.
// discard_block IN OUT   IN from check.py --inputs names the case, which is fixed here
#include <thrust/random.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
constexpr char kHead[] = "thrust::ranlux24 default seed, 48 words over two blocks, then base()()\n";
#ifdef FAULT_USED_BLOCK  // 22 of each block of 223 kept, not 23
using Engine = thrust::random::discard_block_engine<thrust::random::ranlux24_base, 223, 22>;
#else
using Engine = thrust::random::ranlux24;
#endif
static_assert(Engine::block_size == 223 && thrust::random::ranlux24::used_block == 23, "ranlux24 is discard_block<ranlux24_base, 223, 23>");
__host__ __device__ size_t record(uint64_t* w) {
  Engine e;
  for (int i = 0; i < 48; ++i) w[i] = e();
  w[48] = const_cast<Engine::base_type&>(e.base())();  // the next word of the underlying engine
  return 49;
}
int main(int argc, char** argv) {
  FILE* from = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; char head[128] = {};
  const bool known = from && std::fread(head, 1, sizeof head - 1, from) && !std::strcmp(head, kHead);
  static_assert(sizeof kHead < sizeof head, "the name of the inputs has to fit");
  if (from) std::fclose(from);
  FILE* to = known ? std::fopen(argv[2], "wb") : nullptr; if (!to) return 1;
  uint64_t w[49]; const size_t n = record(w);
  return std::fwrite(w, 8, n, to) != n || std::fclose(to);
}
