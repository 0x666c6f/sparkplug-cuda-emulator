# Smaller mipmap levels of cubemaps, read into 8 and 16 bits

`texCubemapGrad<T>` and `texCubemapLayeredGrad<T>` take the level from derivatives, `texCubemapLod<T>` and `texCubemapLayeredLod<T>` take it as it is, and all can give 17 types of 8 and 16 bits. The
[texture test](../texture/README.md) has 207 cases of them without a filter and with two levels or more, 384 reads each. A GB10 (`sm_121a`, CUDA 13.5) gave the digests of their words of 32 bits. There
is no new capture.

An instruction always gives four words of 32 bits, whatever the type is, and nvcc takes their low bits. So the words of the GB10 say what each type must be. [replay.cpp](replay.cpp) reads each case
into words, whose digest must be that of the GB10, and into all 17 types, which must have the low bits of these words.

No other test reads a cubemap into 8 or 16 bits. The high bits for the low ones, put into `emu::take_texel` for one of the four functions alone, went unnoticed by all of them and is refused here.

[check.py](check.py) also wants these to be noticed, by the exact number of types over all cases:

| | Derivatives | A level |
|---|---|---|
| Cases | 98 | 109 |
| Reads that change with the smaller levels and not with the first | 26,827 | 25,297 |
| A level less | 1,612, in all cases | 1,826, in all |
| A level more | 1,468, in 89 | 1,707, in 102; the others are at their last level |
| The texels of the next face | 1,612, in all | 1,826, in all |
| The nearest number that the type has (plain `char` taken as signed, as on x86-64) | 1,360, in all | 1,519, in all |
| The high bits | 1,666: all types in all cases | 1,853: all types in all cases |

For `texCubemapLayeredGrad<short>` the words are those of a `uint4` read with `dPdx.y` in place of `dPdy.z`: nvcc 13.5 builds that read so, and a GB10 gives its bits
([texture_texcubemaplayeredgrad_types](../texture_texcubemaplayeredgrad_types/README.md)). The counts above are the same.

[installed.py](installed.py) does the same with an emulator that is installed and moved.
