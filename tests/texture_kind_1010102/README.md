# Texture objects: 10, 10, 10 and 2 bits

[kinds.cu](kinds.cu) makes `cudaChannelFormatKindUnsignedNormalized1010102` with its own channels (10, 10, 10, 2) and six others over linear memory, pitched memory, a plane, layers of planes and levels, in the modes of [texture_kind_unorm](../texture_kind_unorm/README.md); then pitched memory at normalized coordinates in all four address modes with a border of 0.5, 1, -1 and 0.125, and linear memory of 4, 64 and 4,096 bytes: 84 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a kinds.cu`), the same in two runs. What it shows: the kind takes only its own channels, from any memory, and reads floats in element mode, in point and in linear filtering; a normalized-float read is `cudaErrorInvalidNormSetting`. A point read gives x/1023 for the first three channels and w/3 for the last. Linear filtering widens each channel to 16 bits by repeating its bits and blends them as 16-bit normalized integers. A border is kept in 16 bits for each channel: a point read cuts the first three back to 10 bits and reads the last in 16 (0.125 reads as 8192/65535).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Main does not compile it: the kind is not declared there. Faults that must be noticed:

| Fault | Lines that change, of 84 |
|---|---|
| Each kind asks for another (`replay swap`: normalized kinds of the other sign, compressed and video kinds each other, 10-10-10-2 as unsigned) | 102 |
| Every place one further (`replay move`) | 17 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
