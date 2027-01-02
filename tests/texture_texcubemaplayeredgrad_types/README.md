# texCubemapLayeredGrad into every type of its result

`texCubemapLayeredGrad<T>` can give 29 types: `char`, `signed char`, `short`, `int`, `float`, the unsigned ones, and vectors of one, two and four of them. Installed tests on main called it with 20 to 23 of them
(see the lane's gap list); `int`, `int1`, `int2`, `uint1`, `uint2` and `float1` were among those never called. [read.cu](read.cu) reads two layers of a cubemap with faces of 4 by 4 texels and 3 levels, at layers 0 to 3, -1 and 1000, through
[../texture/read_level_types.cuh](../texture/read_level_types.cuh), into all 29: 72 mipmapped textures of 36 formats (whole numbers of 8, 16 and 32 bits, signed and unsigned, FP16 and FP32,
those of 8 and 16 bits as normalized floats, with one, two and four channels), each twice. The first time with point filtering in a level and between levels, the second with linear filtering in
both where the read gives floats. Address modes, normalizedCoords and 96 places change from texture to texture, on the edges and middles of texels, between them and outside on every side,
with NaN and infinity, with derivatives from zero to 16 texels, negative ones too. Every level has its own texels, the first ones NaN with a payload, signed zeros, subnormals,
infinities and the ends of whole numbers.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a read.cu`): a line for each texture, with the digest of the bytes of all 29 types at the 96
places, then the digests of four ways to make each type from the four words of a `uint4` read at the same places, and last that of the words.

**On the GB10 `short` is not the low bits of the words of a `uint4` read at the same places**, in all 72 lines; every other type is. nvcc 13.5 builds `texCubemapLayeredGrad<short>` with
`dPdx.y` in place of `dPdy.z` (`tex.grad.acube.v4.s32.f32 ..., {dPdx.x, dPdx.y, dPdx.z, dPdx.z}, {dPdy.x, dPdy.y, dPdx.y, dPdx.y}`), and not `short1`, `unsigned short`, any other type or
`texCubemapGrad`. The emulator does the same (`emu::cube_layers_grad_takes_dpdx_y` in `emu/include/texture_indirect_functions.h`).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for the 72 lines of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 72 |
|---|---|
| Every x coordinate moved by 1/64 (`replay move`) | 72 |
| A type is the nearest number it has, the high bits, or the next word (in the capture itself) | 72 each or more |
| `emu::take_texel` gives elements of 16 bits the high half of their word (put into the source by hand) | 72 |
| `texCubemapLayeredGrad<short>` reads with its own `dPdy.z` (the trait off, by hand) | 72 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
