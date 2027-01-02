// bc.cu on the emulator: each block is decoded by emu::decode_block_words. Its lines, or those of a fault:
//   replay thirds: a decoder of the textbook, (2a + b) / 3 of 8 bits and alphas of k / 7 and k / 5, rounded to the nearest, without the sRGB curve
//   replay index: the lowest bit of the index of the first texel of each block is the other one
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string.h>

#include <string>

#include "texture_bc.h"

static std::string wrong;
#define BLOCK_BYTE(i, b) (wrong == "index" && (i) % kBlockBytes == kBlockBytes - 4 ? (b) ^ 1 : (b))
#define main fixture_main
#include "bc.cu"
#undef main

static void textbook(const unsigned char* p, uint32_t words[16][4]) { // the decoder that a GB10 is not
  const bool bc1 = kBlockBytes == 8;
  const unsigned char* q = bc1 ? p : p + 8;
  const int c0 = q[0] | q[1] << 8, c1 = q[2] | q[3] << 8;
  const auto wide = [](int c, int i) { const int v = i == 0 ? c >> 11 : i == 1 ? c >> 5 & 63 : c & 31; return i == 1 ? v << 2 | v >> 4 : v << 3 | v >> 2; };
  int c[4][4];
  for (int i = 0; i < 3; i++) {
    const int a = wide(c0, i), b = wide(c1, i);
    c[0][i] = a, c[1][i] = b;
    if (!bc1 || c0 > c1) c[2][i] = (2 * a + b + 1) / 3, c[3][i] = (a + 2 * b + 1) / 3;
    else c[2][i] = (a + b + 1) / 2, c[3][i] = 0;
  }
  for (int k = 0; k < 4; k++) c[k][3] = bc1 && c0 <= c1 && k == 3 ? 0 : 255;
  const uint32_t indices = q[4] | q[5] << 8 | q[6] << 16 | uint32_t(q[7]) << 24;
  int a[8] = {p[0], p[1]};
  for (int k = 2; k < 8; k++) a[k] = p[0] > p[1] ? ((8 - k) * p[0] + (k - 1) * p[1] + 3) / 7 : k < 6 ? ((6 - k) * p[0] + (k - 1) * p[1] + 2) / 5 : k == 6 ? 0 : 255;
  uint64_t bits = 0;
  for (int i = 0; i < 6; i++) bits |= uint64_t(p[2 + i]) << (8 * i);
  uint8_t texels[16][4];
  for (int i = 0; i < 16; i++) {
    for (int ch = 0; ch < 4; ch++) texels[i][ch] = uint8_t(c[indices >> (2 * i) & 3][ch]);
    if (FORMAT >= 2 && FORMAT < 4) texels[i][3] = uint8_t((p[i / 2] >> (4 * (i % 2)) & 15) * 17);
    if (FORMAT >= 4) texels[i][3] = uint8_t(a[bits >> (3 * i) & 7]);
  }
  for (int i = 0; i < 16; i++)
    for (int ch = 0; ch < 4; ch++) {
      const float v = float(texels[i][ch] / 255.0);
      memcpy(&words[i][ch], &v, 4);
    }
}

void texels(const unsigned char* blocks, uint4* words) {
  const emu::BcFormat kinds[] = {emu::BcFormat::BC1, emu::BcFormat::BC1_SRGB, emu::BcFormat::BC2, emu::BcFormat::BC2_SRGB, emu::BcFormat::BC3, emu::BcFormat::BC3_SRGB};
  for (int n = 0; n < kBlocks; n++) {
    uint32_t w[16][4];
    if (wrong == "thirds") textbook(blocks + n * kBlockBytes, w);
    else emu::decode_block_words(kinds[FORMAT], blocks + n * kBlockBytes, w);
    for (int i = 0; i < 16; i++) {
      const int x = n % kBlocksX * 4 + i % 4, y = n / kBlocksX * 4 + i / 4;
      words[y * kWidth + x] = make_uint4(w[i][0], w[i][1], w[i][2], w[i][3]);
    }
  }
}

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
