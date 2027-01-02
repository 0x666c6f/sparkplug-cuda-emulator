# Compressed blocks: BC1 with sRGB

[bc.cu](bc.cu) makes a CUDA array of BC1 with sRGB (`cudaCreateChannelDesc<cudaChannelFormatKind...>()`) of 256 x 64 texels, 64 x 16 blocks, copies 1,024 blocks into it with `cudaMemcpy3D` (the extent in texels, the pitch in bytes of a row of blocks) and reads every texel at its middle as normalized floats, through [../texture/bc_cases.cuh](../texture/bc_cases.cuh). The blocks are a sweep: every pair of the ends of 5 and 6 bits in both orders, equal colors and colors next to each other, each index everywhere and in every place, the alphas at their ends, and the rest from a fixed random sequence. 128 lines: a run of 8 blocks each, with the digest of the words of its 128 texels and the words of the 16 texels of its first block.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a bc.cu`), the same in two runs. What it shows: the two colors have 5, 6 and 5 bits, widened to 8 by repeating their high bits. The colors between them are not (2a + b) / 3 of 8 bits: red and blue are ((2a + b) · 22) / 8 of the 5-bit numbers, green a + (b - a) · 80 / 256 of the 8-bit ones with a part of (b - a) / 4, as in the NVIDIA mode of the rgbcx library; halfway, in a block whose first color is not above the second, ((a + b) · 33) / 8 and a + (b - a) / 2 the same way, and the fourth color is black. Alpha is 1, or 0 with the black of three-color blocks. The red, green and blue codes go through the sRGB curve of the texture unit, as an 8-bit sRGB texel does; alpha does not. Each texel reads as its code / 255.

[check.py](check.py) runs the same blocks through the decoder of the emulator ([replay.cpp](replay.cpp), `emu::decode_block_words` of `emu/texture_bc.h`) and asks for every line of the GB10, bit for bit. Faults that must be noticed:

| Fault | Lines that change, of 128 |
|---|---|
| The decoder of the textbook, (2a + b) / 3 of 8 bits and alphas of k / 7 and k / 5 (`replay thirds`) | 128 |
| The lowest bit of the index of the first texel of each block the other one (`replay index`) | 128 |

[installed.py](installed.py) does the same with an emulator that is installed and moved. Arrays of these blocks in `cudaMallocArray` and their textures come after #1420 (the kinds of `cudaChannelFormatKind`); this is the decoder they will use (EMU-TEXTURE-BLOCK-COMPRESSED-01).
