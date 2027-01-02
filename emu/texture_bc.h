/* texture_bc.h — the blocks of BC1, BC2 and BC3 (DXT1, DXT3 and DXT5), decoded as a GB10 decodes them (tests/texture_bc1_blocks and the five
 * folders beside it). A block is 4 x 4 texels: 8 bytes of colors, after 8 bytes of alphas for BC2 and BC3. */
#ifndef CUDA_EMU_TEXTURE_BC_H
#define CUDA_EMU_TEXTURE_BC_H

#include <stdint.h>

namespace emu {

enum class BcFormat { BC1, BC1_SRGB, BC2, BC2_SRGB, BC3, BC3_SRGB };

/* The bytes of one block. */
inline int block_bytes(BcFormat b) { return b == BcFormat::BC1 || b == BcFormat::BC1_SRGB ? 8 : 16; }
/* The 16 texels of a block, row by row, as 8-bit codes of red, green, blue and alpha. */
void decode_block(BcFormat b, const unsigned char* bytes, uint8_t texels[16][4]);
/* The same as a normalized-float read of a texture gives them: the words of four floats, red, green and blue through the sRGB curve of the
 * texture unit for the sRGB kinds. */
void decode_block_words(BcFormat b, const unsigned char* bytes, uint32_t words[16][4]);

} // namespace emu

#endif
