# The widest texture of linear memory: `cudaDeviceGetTexture1DLinearMaxWidth`

[width.cu](width.cu) asks `cudaDeviceGetTexture1DLinearMaxWidth` about every kind of `cudaChannelFormatKind` from -1 to 46 with 1 to 4 channels of 0, 1, 7, 8, 16, 24, 32, 64 and 128 bits, about channels of other widths, with gaps and of 10-10-10-2, about the formats of `float`, `uchar4`, `half`, `half4`, `float2` and `int4`, on devices that are not, and with a null width or format, alone and together with the other errors. 1,761 lines: the number, what is asked, the error and the width, 388062927450 (0x5a5a5a5a5a) where the call left it alone.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a width.cu`), the same in two runs. What it shows:

- The width is 2^32 bytes of elements, at most 2^30 of them: 1,073,741,824 for 1 to 4 bytes (`float`, `uchar4`, `half`), 536,870,912 for 8 and 268,435,456 for 16. The bytes of an element are those of its channels: signed and unsigned of 1, 2 and 4 channels of 8, 16 and 32 bits, floats of 16 and 32, the normalized kinds of 8 and 16 bits, 10-10-10-2 (4 bytes) and NV12 (3). For the compressed kinds they are those of a block: 8 for BC1 and BC4, 16 for BC2, BC3, BC5, BC6H and BC7, with sRGB or a sign.
- Each kind has its own channels: 8, 8, 8, 0 for NV12, 8, 8, 8, 8 for BC1 to BC3 and BC7, 16, 16, 16, 0 for BC6H, 10, 10, 10, 2 for 10-10-10-2 alone. Other channels, gaps, 3 channels of the plain kinds, floats of 8 bits, other kinds and none are `cudaErrorInvalidChannelDescriptor` (20); the width stays.
- The kinds of packed, semi-planar and planar video with their own channels are `cudaErrorInvalidValue` (1).
- A null format is 1. A format of the wrong channels is 20 before a null width (1) and before a device that is not, -1, 1, 2 or 1000 (`cudaErrorInvalidDevice`, 101).

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 1,761 |
|---|---|
| The device asked about first, before the format and the width (`replay device`) | 5 |
| 2^32 / the bytes of the bits of the channels, without the cap of 2^30 and the blocks of the compressed kinds (`replay bits`) | 29 |

[installed.py](installed.py) does the same with an emulator that is installed and moved. Sparse and deferred-mapping arrays (the rest of EMU-TEXTURE-LINEAR-WIDTH-SPARSE-01) need the mapping calls of the runtime and are not here.
