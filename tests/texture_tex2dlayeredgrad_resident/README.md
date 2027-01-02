# tex2DLayeredGrad with isResident into every type of its result

CUDA declares `tex2DLayeredGrad<T>(..., bool* isResident)` for the 29 types of `tex2DLayeredGrad<T>`. Installed tests on main called it with `float4`, `int4` and `uint4` alone (see the lane's gap list).
[read.cu](read.cu) reads three layers of 8 by 5 texels, at layers 0 to 3, -1 and 1000 with 4 mipmap levels through it, with [../texture/read_resident.cuh](../texture/read_resident.cuh), into all 29: 72 textures of 36 formats (whole numbers of 8, 16 and 32
bits, signed and unsigned, FP16 and FP32, those of 8 and 16 bits as normalized floats, with one, two and four channels), each twice, first with point filtering and then linear where the read
gives floats. Address modes, normalizedCoords and 96 places change from texture to texture, outside on every side, with NaN and infinity, with derivatives from 0 to 16 texels.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a read.cu`): for each texture the digest of all 29 types, of four ways to make them from
`uint4` reads of the same form, of those reads, and the number and digest of the 30 flags of each place. On the GB10 each type is the low bits of its words, and every flag is true: these arrays
are not sparse, and a place outside them is resident too.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for the 72 lines of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 72 |
|---|---|
| Every x coordinate moved by 1/64 (`replay move`) | 15 |
| A type is the nearest number it has, the high bits, or the next word (in the capture itself) | in all lines |
| `emu::take_texel` gives elements of 16 bits the high half of their word (put into the source by hand) | 72 |
| `emu::take_texel` says a texel is not resident when its first word is 3 modulo 7 (put into the source by hand) | 57 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
