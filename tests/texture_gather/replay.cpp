// The cases of ../texture/capture.cu that read with tex2Dgather, through CUDA's own name, with the public headers of an installed emulator and no more. A line for each case: its number,
// its name, the digest of its reads, that of the next channel in place of the one asked for, how many reads ask for a channel that the texels have, how many of these differ on the
// next channel, how many ask for one that they do not have, and how many change with the other channels of the texels and of the border. Then the digest of the reads with
// the four texels taken from another corner first ({0, 0}, {1, 0}, {1, 1}, {0, 1} in place of {0, 1}, {1, 1}, {1, 0}, {0, 0}: the words of each read backwards), and how many reads that changes.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)
#define main main_of_the_whole_test // its textures and kernels are used here, and not its program
#include "../texture/capture.cu"
#undef main

constexpr size_t kGuard = 1024; // as many words as a block of threads could write
constexpr unsigned kUntouched = 0xC5A6937Eu;
static std::vector<unsigned> words_of(const Case& c, int number) {
  Object o = make(c, number);
  ok(o.error, "cudaCreateTextureObject", number);
  const int n = (int)c.queries.size();
  std::vector<unsigned> room(4 * (size_t)n + 2 * kGuard, kUntouched); // the words of the reads, between two guards
  unsigned* const out = &room[kGuard];
  if (c.number) LAUNCH(read_all<float4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  else if (c.kind == cudaChannelFormatKindSigned) LAUNCH(read_all<int4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  else LAUNCH(read_all<uint4>, n)(o.id, c.queries.data(), out, c.op, c.sparse, n);
  release(o, number);
  for (size_t i = 0; i < kGuard; i++)
    if (room[i] != kUntouched || room[room.size() - 1 - i] != kUntouched) {
      printf("case %d writes beside its words\n", number);
      exit(5);
    }
  return std::vector<unsigned>(out, out + 4 * (size_t)n);
}
static Case next_channel(Case c) {
  for (Query& q : c.queries) q.layer = (q.layer & 3) == 3 ? 0 : (q.layer & 3) + 1;
  return c;
}
static Case others(Case c, int channel) { // no texel, and not the border, keeps its value in another channel than this
  const size_t size = c.bits / 8;
  for (size_t i = 0; i < c.texels.size(); i++)
    if ((int)(i / size % c.channels) != channel) c.texels[i] = (unsigned char)~c.texels[i];
  for (int k = 0; k < 4; k++) {
    uint32_t old, now;
    const float v = c.border[k] >= 1 ? 0.0f : 1.0f;
    memcpy(&old, &c.border[k], 4), memcpy(&now, &v, 4);
    if (k != channel) c.border[k] = from_bits(now | (~old & 0xFFu)); // narrow integers have the last bits of the number
  }
  return c;
}

int main() {
  for (int number = 0; number < kCases; number++) {
    const Case c = make_case(number);
    if (c.op != GATHER) continue;
    const std::vector<unsigned> words = words_of(c, number), next = words_of(next_channel(c), number);
    std::vector<std::vector<unsigned>> alone;
    for (int k = 0; k < 4; k++) alone.push_back(words_of(others(c, k), number));
    int there = 0, apart = 0, absent = 0, leaks = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      const int channel = c.queries[i / 4].layer & 3;
      leaks += memcmp(&words[i], &alone[channel][i], 16) != 0;
      if (channel >= c.channels) absent++;
      else there++, apart += memcmp(&words[i], &next[i], 16) != 0;
    }
    std::vector<unsigned> corner(words.size());
    int turned = 0;
    for (size_t i = 0; i < words.size(); i += 4) {
      for (int k = 0; k < 4; k++) corner[i + k] = words[i + 3 - k];
      turned += memcmp(&words[i], &corner[i], 16) != 0;
    }
    printf("%d %s", number, c.name);
    for (const auto* w : {&words, &next}) printf(" %016llx", digest(w->data(), w->size() * 4));
    printf(" %d %d %d %d %016llx %d\n", there, apart, absent, leaks, digest(corner.data(), corner.size() * 4), turned);
  }
  return 0;
}
