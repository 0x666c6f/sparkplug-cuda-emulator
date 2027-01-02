// The cubemaps of ../texture/capture.cu with more than one mipmap level and no filter, read with derivatives (texCubemapGrad, texCubemapLayeredGrad) and with a level (texCubemapLod,
// texCubemapLayeredLod) into all 17 types of 8 and 16 bits, with the public headers of an installed emulator and no more. A line for each case: its number, its name, the digest of its words,
// whether each type has the low bits of these words; how many of the types show a level less, a level more, the next face, the nearest number and the high bits; and how many reads change with the
// smaller levels and not with the first.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <type_traits>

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
static Case inverted(Case c, size_t from, size_t to) { // no texel in this part keeps its value
  for (size_t i = from; i < to; i++) c.texels[i] = (unsigned char)~c.texels[i];
  return c;
}
static Case next_face(Case c) { // each face has the texels of the one after it
  size_t at = 0;
  for (int l = 0; l < c.levels; l++) {
    const size_t face = (size_t)side(c.w, l) * side(c.h, l) * c.channels * c.bits / 8, end = at + face * c.d;
    std::rotate(c.texels.begin() + at, c.texels.begin() + at + face, c.texels.begin() + end);
    at = end;
  }
  return c;
}
static Case moved(Case c, float levels) { return c.bias += levels, c.low += levels, c.high += levels, c; } // the limits too: some cases have one level only


#define SMALL(X) X(char) X(signed char) TYPES4(X, char) X(unsigned char) TYPES4(X, uchar) X(short) TYPES4(X, short) X(unsigned short) TYPES4(X, ushort)
constexpr int kSmallBytes = 0 SMALL(SIZE), kSmallTypes = 0
#define ONE(T) +1
    SMALL(ONE);
#undef ONE
__global__ void read_small(cudaTextureObject_t t, const Query* q, unsigned char* out, int op, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int at = i * kSmallBytes;
#define ONE(T) at = put(out, at, fetch<T>(op, t, q[i]));
  SMALL(ONE)
#undef ONE
}
/* All types of each read, one behind the other. */
static std::vector<unsigned char> small_of(const Case& c, int number) {
  Object o = make(c, number);
  ok(o.error, "cudaCreateTextureObject", number);
  const int n = (int)c.queries.size();
  std::vector<unsigned char> bytes((size_t)n * kSmallBytes);
  LAUNCH(read_small, n)(o.id, c.queries.data(), bytes.data(), c.op, n);
  release(o, number);
  return bytes;
}
/* The same from the words of the reads. */
enum Part { LOW, HIGH, NEAREST };
template <class T>
static int made(unsigned char* to, int at, const unsigned* words, Part part) {
  typedef typename __nv_itex_trait<T>::element E;
  constexpr int bits = 8 * sizeof(E);
  // Plain char is signed on x86-64 and unsigned on AArch64; the nearest number is taken as for signed char on both, so that the counts are the same.
  typedef typename std::conditional<std::is_same<E, char>::value, signed char, E>::type R;
  constexpr long long least = std::numeric_limits<R>::min(), most = std::numeric_limits<R>::max();
  for (int i = 0; i < (int)(sizeof(T) / sizeof(E)); i++) {
    unsigned w = words[i];
    if (part == HIGH) w >>= 32 - bits;
    if (part == NEAREST) w = (unsigned)std::min(std::max(least < 0 ? (long long)(int)w : (long long)w, least), most);
    for (int b = 0; b < bits; b += 8) to[at++] = (unsigned char)(w >> b);
  }
  return at;
}
/* With `short_words`, short has the low bits of these: a GB10 reads texCubemapLayeredGrad<short> with dPdx.y for dPdy.z, as nvcc 13.5 builds it (see
 * ../texture_texcubemaplayeredgrad_types). */
static std::vector<unsigned char> small_from(const std::vector<unsigned>& words, Part part, const std::vector<unsigned>* short_words = nullptr) {
  std::vector<unsigned char> bytes(words.size() / 4 * kSmallBytes);
  int at = 0;
  for (size_t i = 0; i < words.size(); i += 4) {
#define ONE(T) at = made<T>(bytes.data(), at, &(short_words && std::is_same<T, short>::value ? *short_words : words)[i], part);
    SMALL(ONE)
#undef ONE
  }
  return bytes;
}
static Case as_nvcc_builds_short(Case c) {
  for (Query& q : c.queries) q.dy[2] = q.dx[1];
  return c;
}
/* How many of the types have another value in some read. */
static int types_apart(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
  int from = 0, types = 0;
#define ONE(T)                                                                                               \
  {                                                                                                          \
    bool apart = false;                                                                                      \
    for (size_t i = from; i < a.size(); i += kSmallBytes) apart |= memcmp(&a[i], &b[i], sizeof(T)) != 0;     \
    types += apart, from += (int)sizeof(T);                                                                  \
  }
  SMALL(ONE)
#undef ONE
  return types;
}

int main() {
  for (int number = 0; number < kRandom; number++) {
    const int op = number % OPS;
    if (op != LCUBE && op != LCUBEL && op != GCUBE && op != GCUBEL) continue;
    const Case c = make_case(number);
    if (c.levels < 2 || c.filter) continue;
    const size_t all = c.texels.size(), first = (size_t)c.w * c.h * c.d * c.channels * c.bits / 8;
    const std::vector<unsigned> words = words_of(c, number), larger = words_of(inverted(c, 0, first), number), smaller = words_of(inverted(c, first, all), number);
    const std::vector<unsigned char> small = small_of(c, number);
    int below = 0;
    for (size_t i = 0; i < words.size(); i += 4) below += !memcmp(&words[i], &larger[i], 16) && memcmp(&words[i], &smaller[i], 16);
    const std::vector<unsigned> short_words = op == GCUBEL ? words_of(as_nvcc_builds_short(c), number) : words;
    printf("%d %s %016llx %d", number, c.name, digest(words.data(), words.size() * 4), small == small_from(words, LOW, &short_words));
    for (const auto& other : {small_of(moved(c, -1), number), small_of(moved(c, 1), number), small_of(next_face(c), number), small_from(words, NEAREST, &short_words), small_from(words, HIGH, &short_words)}) printf(" %d", types_apart(small, other));
    printf(" %d\n", below);
  }
  return kSmallTypes == 17 ? 0 : 6;
}
