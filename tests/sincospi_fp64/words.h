// The words of the random families, the same on the host of the capture and in the emulator's check: family g, chunk c of 2^20, word i.
#include <cstdint>
static inline uint64_t family_word(int g, uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u, z = (z ^ (z >> 27)) * 0x94D049BB133111EBu, z ^= z >> 31;
  if (g == 1) return (z & 0x800FFFFFFFFFFFFFu) | uint64_t(960 + (z >> 52) % 130) << 52;   // from 2^-63 to 2^66, both signs
  if (g == 2) return (z & 0x800FFFFFFFFFFFFFu) | uint64_t(1010 + (z >> 52) % 21) << 52;   // from 2^-13 to 2^8, both signs
  return z;                                                                                 // any word
}
static inline uint64_t family_seed(int g, int c) { return uint64_t(g + 1) << 40 | uint64_t(c); }
#ifndef __CUDACC__  // the replay asks each answer of sincospi as a function of one double
static inline double sincospi_sin(double x) { double s, c; sincospi(x, &s, &c); return s; }
static inline double sincospi_cos(double x) { double s, c; sincospi(x, &s, &c); return c; }
#endif
