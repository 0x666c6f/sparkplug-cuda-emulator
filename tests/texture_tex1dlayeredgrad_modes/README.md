# tex1DLayeredGrad on FP16 and sRGB texels in every mode

Installed tests on main read FP16 and sRGB texels with `tex1DLayeredGrad` in some of the 16 combinations of address mode, filter and normalizedCoords only (measured on main; see the lane's gap list).
[read.cu](read.cu) reads three layers of a line of 8 texels, at layers 0 to 3, -1 and 1000, with 4 mipmap levels, through [../texture/read_modes.cuh](../texture/read_modes.cuh), in all of them: 96 textures, FP16 and sRGB bytes with one, two and
four channels, times wrap, clamp, mirror and border on every axis, times point and linear filtering (in a level and between levels), times normalizedCoords 0 and 1. The texels are NaN with a payload, signed zeros,
subnormals and infinities first; the border colour has 0.3, which neither FP16 nor 8 bits hold. 96 places reach outside on every side, with NaN and infinity, with derivatives from 0 to 16 texels.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a read.cu`): a line for each texture with the digest of its float4 reads. The GB10 makes
every texture, also wrap and mirror without normalized coordinates.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for the 96 lines of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 96 |
|---|---|
| Every x coordinate moved by 1/64 (`replay move`) | 39 |
| Wrap for mirror and clamp for border, and back (`replay swap`) | 72 |
| A border of FP16 rounded to nearest, in `emu/texture.cpp` (by hand, as in `tests/texture/falsify.py`) | 12 |
| sRGB codes keep the digits of their value, in `emu/texture.cpp` (by hand, as in `tests/texture/falsify.py`) | 16 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
