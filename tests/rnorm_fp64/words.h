// The vectors of the random families, the same on the host of the capture and in the emulator's check: family g, chunk c of 2^18 vectors, vector i.
// Each vector has a dim from -2 to 40 (mostly 1 to 20) and 40 words; only the first dim are asked, and the first always.
#include <cstdint>
static inline uint64_t family_next(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u, z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}
static inline int family_vector(int g, uint64_t& s, uint64_t (&w)[40]) {
  const uint64_t d = family_next(s), e = family_next(s);
  const int dim = d % 8 == 0 ? int(d >> 40) % 43 - 2 : int(d >> 40) % 20 + 1;
  for (int i = 0; i < 40; ++i) {
    const uint64_t z = family_next(s);
    if (g == 0) w[i] = z;                                                                       // any word
    else if (g == 1) w[i] = (z & 0x800FFFFFFFFFFFFFu) | (uint64_t(1023 - 600 + (e >> 53) % 1200 + (z >> 52) % 9) << 52);  // one scale near 2^-600 .. 2^600
    else w[i] = z % 7 == 0 ? (e & 0x7FFFFFFFFFFFFFFFu) | (z & 0x8000000000000000u) : (z & 0x800FFFFFFFFFFFFFu) | (uint64_t(1023 + (e >> 56) % 60 - 30) << 52);  // repeated largest, signs
  }
  return dim;
}
static inline uint64_t family_seed(int g, int c) { return uint64_t(g + 1) << 40 | uint64_t(c) | 0x5000000000ull; }
