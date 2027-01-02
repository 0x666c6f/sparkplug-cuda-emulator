// The words of the random families, the same on the host of the capture and in the emulator's check: family g, chunk c, the arguments of each answer one after the other.
#include <cstdint>
static inline uint64_t family_word(int g, uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15u);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u, z = (z ^ (z >> 27)) * 0x94D049BB133111EBu, z ^= z >> 31;
  if (g == 1) return (z & 0x800FFFFFFFFFFFFFu) | uint64_t(960 + (z >> 52) % 130) << 52;   // from 2^-63 to 2^66, both signs
  if (g == 2) return (z & 0x800FFFFFFFFFFFFFu) | ((z >> 52) % 2047) << 52;              // any finite exponent, so that squares leave the range
  return z;                                                                               // any word
}
static inline uint64_t family_seed(int g, int c) { return uint64_t(g + 1) << 40 | uint64_t(c); }
