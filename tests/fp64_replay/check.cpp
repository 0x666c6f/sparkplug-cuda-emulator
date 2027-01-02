// SPDX-License-Identifier: Apache-2.0
// check EDGES FAMILIES CHUNKS [wrong]    FN (a -DFN= name) of ARITY doubles (-DARITY=, 1 by default) against a GB10, for the *_fp64 fixtures: see their README.md. It asks each edge word and the
// first CHUNKS chunks of each family of the fixture's words.h, and prints the edge answers and the chunks that are not the GB10's, of all. wrong: each expected
// edge word and each first result word of a chunk with its last bit turned.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <cstring>
#include <string>
#include <vector>
#include "device_math.h"
#include "words.h"
#define TEXT(x) #x
#define NAME_OF(x) TEXT(x)
#define NAME NAME_OF(FN)

static std::string sha256(const unsigned char* p, size_t n) {
  static const uint32_t k[64] = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
                                 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d,
                                 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e,
                                 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
                                 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::vector<unsigned char> m(p, p + n);
  m.push_back(0x80);
  while (m.size() % 64 != 56) m.push_back(0);
  for (int i = 7; i >= 0; --i) m.push_back((unsigned char)((uint64_t(n) * 8) >> (8 * i)));
  auto rot = [](uint32_t x, int r) { return x >> r | x << (32 - r); };
  for (size_t b = 0; b < m.size(); b += 64) {
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(m[b + 4 * i]) << 24 | uint32_t(m[b + 4 * i + 1]) << 16 | uint32_t(m[b + 4 * i + 2]) << 8 | m[b + 4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ w[i - 2] >> 10);
    std::memcpy(v, h, sizeof v);
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = v[7] + (rot(v[4], 6) ^ rot(v[4], 11) ^ rot(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      const uint32_t t2 = (rot(v[0], 2) ^ rot(v[0], 13) ^ rot(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      std::memmove(v + 1, v, 7 * sizeof *v);
      v[4] += t1, v[0] = t1 + t2;
    }
    for (int i = 0; i < 8; ++i) h[i] += v[i];
  }
  char out[65];
  for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
  return out;
}

// With -DMULTI_NAN_AS_CLASS a NaN answer of two or more NaN arguments counts as the NaN 7FF8000000000000, on both sides: the GB10's choice among them follows
// its register order (see the fixture's README).
#ifdef MULTI_NAN_AS_CLASS
static bool many_nans(const uint64_t* w, int n) {
  int nans = 0;
  for (int j = 0; j < n; ++j) nans += (w[j] & 0x7FFFFFFFFFFFFFFFu) > 0x7FF0000000000000u;
  return nans > 1;
}
static uint64_t as_class(uint64_t r) { return (r & 0x7FFFFFFFFFFFFFFFu) > 0x7FF0000000000000u ? 0x7FF8000000000000u : r; }
#endif
#ifndef ARITY
#define ARITY 1  // the number of double arguments of FN; each answer of a family takes ARITY words of it, one after the other
#endif
static uint64_t answer(const uint64_t (&w)[ARITY]) {
  double x[ARITY];
  std::memcpy(x, w, sizeof x);
#if ARITY == 1
  const double r = FN(x[0]);
#elif ARITY == 2
  const double r = FN(x[0], x[1]);
#elif ARITY == 3
  const double r = FN(x[0], x[1], x[2]);
#else
  const double r = FN(x[0], x[1], x[2], x[3]);
#endif
  uint64_t v;
  std::memcpy(&v, &r, 8);
  return v;
}

int main(int argc, char** argv) {
  const bool wrong = argc == 5 && !std::strcmp(argv[4], "wrong");
  std::FILE* const e = argc == 4 || wrong ? std::fopen(argv[1], "r") : nullptr;
  std::FILE* const f = e ? std::fopen(argv[2], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "check EDGES FAMILIES CHUNKS [wrong]\n"), 2;
  const int chunks = std::atoi(argv[3]);
  int edges = 0, refused = 0, asked = 0, off = 0;
  char line[256];
  while (std::fgets(line, sizeof line, e)) {
    uint64_t x[ARITY], want;
    if (*line == '#') continue;
    const char* at = line;
    int used = 0;
    bool whole = true;
    for (uint64_t& v : x) whole = whole && std::sscanf(at, "%" SCNx64 "%n", &v, &used) == 1, at += used;
    if (!whole || std::sscanf(at, "%" SCNx64, &want) != 1) return std::fprintf(stderr, "a line ends early: %s", line), 2;
    ++edges;
    uint64_t got = answer(x);
#ifdef MULTI_NAN_AS_CLASS
    if (many_nans(x, ARITY)) got = as_class(got), want = as_class(want);
#endif
    if (got == (want ^ uint64_t(wrong))) continue;
    ++refused;
    if (!wrong) std::fprintf(stderr, "%s of %016" PRIX64 "... is %016" PRIX64 ", not %016" PRIX64 "\n", NAME, x[0], answer(x), want);
  }
  std::vector<unsigned char> bytes(8u << 20);
  while (std::fgets(line, sizeof line, f)) {
    int g, c;
    char digest[65];
    if (*line == '#') continue;
    if (std::sscanf(line, "%d %d %64s", &g, &c, digest) != 3) return std::fprintf(stderr, "a line ends early: %s", line), 2;
    if (c >= chunks) continue;
    uint64_t s = family_seed(g, c);
    for (size_t i = 0; i < bytes.size(); i += 8) {
      uint64_t x[ARITY];
      for (uint64_t& v : x) v = family_word(g, s);
      uint64_t r = answer(x);
#ifdef MULTI_NAN_AS_CLASS
      if (many_nans(x, ARITY)) r = as_class(r);
#endif
      r ^= uint64_t(wrong && i == 0);
      for (int b = 0; b < 8; ++b) bytes[i + b] = (unsigned char)(r >> (8 * b));
    }
    ++asked;
    const std::string observed = sha256(bytes.data(), bytes.size());
    if (observed == digest) continue;
    ++off;
    if (!wrong) {
      std::fprintf(stderr, "family %d chunk %d: not the GB10's words\n", g, c);
      std::fprintf(stderr, "GB10 mismatch: expected=%s observed=%s\n", digest, observed.c_str());
    }
  }
  std::fclose(e), std::fclose(f);
  std::printf("%d of %d edges refused, %d of %d chunks refused\n", refused, edges, off, asked);
}
