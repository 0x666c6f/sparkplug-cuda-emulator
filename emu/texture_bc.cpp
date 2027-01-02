/* texture_bc.cpp — BC1, BC2 and BC3 blocks with the arithmetic of a GB10.
 *
 * The two colors have 5, 6 and 5 bits, widened to 8 by repeating their high bits. The colors between them are not (2a + b) / 3 of 8 bits:
 * red and blue are ((2a + b) · 22) / 8 of the 5-bit numbers, and green a + (b - a) · 80 / 256 of the 8-bit ones with a part of (b - a) / 4, as in the
 * NVIDIA mode of the rgbcx library; halfway (BC1 with the first color not above the second) is ((a + b) · 33) / 8 and a + (b - a) / 2 the same way.
 * The alphas of BC3 between the two are a0 + (a1 - a0) · w / 2048, rounded to the nearest, with w = 289, 578, 892, 1156, 1470 and 1759 for six of them,
 * or 385, 770, 1278 and 1663 for four (then 0 and 255). BC2 has alphas of 4 bits, widened by repeating them. */
#include "texture_bc.h"

#include <string.h>

namespace emu {
#include "texture_tables.inc" // linear_from_srgb
}

namespace emu {
namespace {

int part(int d, int q) { return d / q; } // toward zero, as C has it
uint8_t between5(int a, int b) { return uint8_t(((2 * a + b) * 22) / 8); }
uint8_t between6(int a, int b) { const int d = b - a; return uint8_t((256 * a + part(d, 4) + 128 + d * 80) >> 8); }
uint8_t half5(int a, int b) { return uint8_t(((a + b) * 33) / 8); }
uint8_t half6(int a, int b) { const int d = b - a; return uint8_t((256 * a + part(d, 4) + 128 + d * 128) >> 8); }
uint8_t wide5(int v) { return uint8_t(v << 3 | v >> 2); }
uint8_t wide6(int v) { return uint8_t(v << 2 | v >> 4); }

void colors(const unsigned char* p, bool three, uint8_t texels[16][4]) {
  const int c0 = p[0] | p[1] << 8, c1 = p[2] | p[3] << 8;
  const int r0 = c0 >> 11, g0 = c0 >> 5 & 63, b0 = c0 & 31, r1 = c1 >> 11, g1 = c1 >> 5 & 63, b1 = c1 & 31;
  uint8_t c[4][4] = {{wide5(r0), wide6(g0), wide5(b0), 255}, {wide5(r1), wide6(g1), wide5(b1), 255}};
  if (!three || c0 > c1) {
    const uint8_t two[4] = {between5(r0, r1), between6(c[0][1], c[1][1]), between5(b0, b1), 255};
    const uint8_t three_[4] = {between5(r1, r0), between6(c[1][1], c[0][1]), between5(b1, b0), 255};
    memcpy(c[2], two, 4), memcpy(c[3], three_, 4);
  } else {
    const uint8_t two[4] = {half5(r0, r1), half6(c[0][1], c[1][1]), half5(b0, b1), 255};
    memcpy(c[2], two, 4), memset(c[3], 0, 4); // black with alpha 0
  }
  const uint32_t indices = uint32_t(p[4]) | uint32_t(p[5]) << 8 | uint32_t(p[6]) << 16 | uint32_t(p[7]) << 24;
  for (int i = 0; i < 16; i++) memcpy(texels[i], c[indices >> (2 * i) & 3], 4);
}

} // namespace

void decode_block(BcFormat b, const unsigned char* bytes, uint8_t texels[16][4]) {
  if (b == BcFormat::BC1 || b == BcFormat::BC1_SRGB) return colors(bytes, true, texels);
  colors(bytes + 8, false, texels);
  if (b == BcFormat::BC2 || b == BcFormat::BC2_SRGB) {
    for (int i = 0; i < 16; i++) texels[i][3] = uint8_t((bytes[i / 2] >> (4 * (i % 2)) & 15) * 17);
    return;
  }
  const int a0 = bytes[0], a1 = bytes[1];
  static const int kSix[] = {289, 578, 892, 1156, 1470, 1759}, kFour[] = {385, 770, 1278, 1663};
  int a[8] = {a0, a1};
  for (int k = 2; k < 8; k++) {
    const int w = a0 > a1 ? kSix[k - 2] : k < 6 ? kFour[k - 2] : 0;
    a[k] = a0 > a1 || k < 6 ? (2048 * a0 + (a1 - a0) * w + 1024) >> 11 : k == 6 ? 0 : 255;
  }
  uint64_t indices = 0;
  for (int i = 0; i < 6; i++) indices |= uint64_t(bytes[2 + i]) << (8 * i);
  for (int i = 0; i < 16; i++) texels[i][3] = uint8_t(a[indices >> (3 * i) & 7]);
}

void decode_block_words(BcFormat b, const unsigned char* bytes, uint32_t words[16][4]) {
  uint8_t texels[16][4];
  decode_block(b, bytes, texels);
  const bool srgb = b == BcFormat::BC1_SRGB || b == BcFormat::BC2_SRGB || b == BcFormat::BC3_SRGB;
  for (int i = 0; i < 16; i++)
    for (int c = 0; c < 4; c++) {
      const float v = float(texels[i][c] / 255.0);
      uint32_t bits;
      memcpy(&bits, &v, 4);
      words[i][c] = srgb && c < 3 ? linear_from_srgb(texels[i][c]) : bits;
    }
}

} // namespace emu
