# Several samples from one and two channels, at a moved level

`tex2DGrad`, `tex2DLayeredGrad`, `texCubemapGrad` and `texCubemapLayeredGrad` with `maxAnisotropy` over 1 from texels of one channel (240 lines) and of two (240), where the texture object has a
`mipmapLevelBias`, a `minMipmapLevelClamp`, a `maxMipmapLevelClamp`, or more of them. Ten limits of samples from 2 to 1,000, ten kinds of texels, and the filters are mixed. `gb10.txt` has a digest of
all four words of 512 reads for each line, the same in two runs of [level.cu](level.cu) on a GB10 (`sm_121a`, CUDA 13.5).

[texture_aniso_channels](../texture_aniso_channels/README.md) has these channels at the level that the derivatives give, and [texture_aniso_level](../texture_aniso_level/README.md) has moved levels with
four channels. Here both come together. No rule was needed for it: the emulator gave all 480 digests before the GB10 did.

[check.py](check.py) wants all digests, and wrong textures to be noticed with one channel and with two:

| Wrong | Lines that change |
|---|---|
| One channel for two, and two for one | all 480 |
| One level more of bias | 199 |
| No bias | 153, all with a bias |
| No lowest level | 147, all with a lowest level |
| No highest level | 143, all with a highest level |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_level_channels/level.cu -o level && ./level > gb10.txt
```
