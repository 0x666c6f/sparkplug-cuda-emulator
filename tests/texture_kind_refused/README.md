# Texture objects: kinds that are not read

[kinds.cu](kinds.cu) makes `cudaChannelFormatKindNone`, NV12, the 14 block-compressed kinds, the 14 packed, semi-planar and planar kinds and two numbers that are no kind (-1 and 46), each with the channels `cudaCreateChannelDesc<kind>()` gives it and with six others, over linear memory, pitched memory, planes, layers and levels; and calls `cudaCreateChannelDesc<kind>()` and `cudaCreateChannelDescNV12()` for all of them: 2,233 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a kinds.cu`), the same in two runs. What it shows: with other channels, and for None, -1 and 46 with any, every call answers `cudaErrorInvalidChannelDescriptor`. With their own channels: NV12 is `cudaErrorInvalidValue` everywhere; the packed, semi-planar and planar kinds make no array (`cudaErrorInvalidValue`), and a texture over memory is `cudaErrorInvalidValue` in element mode and `cudaErrorInvalidNormSetting` in normalized-float mode. The block-compressed kinds over memory answer the other way round (BC6H as the video kinds). Arrays of compressed blocks are made and read on a GB10; the emulator stops at them with a message, so those lines are left out (EMU-TEXTURE-BLOCK-COMPRESSED-01).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Main does not compile it: the kinds are not declared there. Faults that must be noticed:

| Fault | Lines that change, of 2233 |
|---|---|
| Each kind asks for another (`replay swap`: normalized kinds of the other sign, compressed and video kinds each other, 10-10-10-2 as unsigned) | 2019 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
