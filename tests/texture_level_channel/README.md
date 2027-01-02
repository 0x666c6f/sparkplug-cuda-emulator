# The mipmap level of several samples, from one channel

`tex2DGrad`, `tex2DLayeredGrad`, `texCubemapGrad` and `texCubemapLayeredGrad` with `maxAnisotropy` over 1 from one channel of FP32. Every texel holds the number of its level, so a read gives the level
it was made at. [aniso_level.txt](../texture/aniso_level.txt) has digests of 768 such reads a line from a GB10 (`sm_121a`, CUDA 13.5). There is no new capture.

Until now only the rule by itself was compared with them, in `aniso_level.cpp`, and not the emulator. 198 of the 308 lines are here: planes, layers and cubemaps, eleven limits from 2 on, without a
filter and with one, with `disableTrilinearOptimization` and without. The other lines read with `tex1DGrad` or have a level bias.

| Reads in these lines | |
|---|---|
| 130,350 | The emulator takes them, 40,128 of them between two levels |
| 21,714 | A derivative is NaN, infinite or subnormal. The emulator stops with "a gradient read with maxAnisotropy over 1 is not there" |

Flat levels show at which level the GB10 makes a read of the second kind, and not which texels it takes, so these still stop. In their place [check.py](check.py) puts the level by the rule, from
[reference.cpp](reference.cpp). All 198 digests are then those of the GB10.

Wrong textures are noticed: with the number of the next level in each level, every read gives 256 more. With the number in y and 0 in x, 85,237 reads change; the others are of the first level, whose number is 0.
Four derivatives, NaN, both infinities and a subnormal, must stop with their name.

[installed.py](installed.py) does the same with an emulator that is installed and moved. The reference is a program of the build tree there.
