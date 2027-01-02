# tex2Dgather from several mipmap levels without normalized coordinates

CUDA 13.5 says that `normalizedCoords` must be set for a mipmapped array. A GB10 (`sm_121a`) takes a texture without it all the same. [gather.cu](gather.cu) gathers from arrays with three
levels, whole and through views of the first or last two, and next to them from arrays with one level and with none: 12 x 20 and 33 x 7 texels, FP32, FP16, 8 bits as fractions and 32-bit
integers with one to four channels, each address mode, and `normalizedCoords` 0 and 1. Each texture is read at 1,024 places in shares of a side and at the same in texels, from channels 0 to 3.
`gb10.txt` has the 320 lines of the GB10, the same in two runs. The emulator gave all of them before they were taken.

- **Several levels, 0**: coordinates are shares of a side of the first level, of the view if there is one. Wrap and mirror act as clamp; clamp and border read as with 1.
- **One level or none, 0**: coordinates are texels, and wrap and mirror act as clamp too.

[check.py](check.py) wants all lines, and that `normalizedCoords` 1 for 0, and wrap for clamp, change the reads that they must and no others. A gather that begins at another corner
({0, 0}, {1, 0}, {1, 1}, {0, 1} in place of {0, 1}, {1, 1}, {1, 0}, {0, 0}; `replay corner` turns the four words of each read) must change all 320 lines, 280 of them in both digests. The same
fault put into `emu/texture.cpp` gives those very lines. [replay.cpp](replay.cpp) is the same program on
the emulator. [installed.py](installed.py) does the same with an emulator that is installed and moved. What bias, limits and filters do is in [../texture_mip_gather](../texture_mip_gather/README.md): nothing.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_gather_unnormalized/gather.cu -o gather && ./gather > gb10.txt
```
