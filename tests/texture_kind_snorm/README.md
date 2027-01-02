# Texture objects: signed normalized kinds

[kinds.cu](kinds.cu) makes the six signed normalized kinds of CUDA, `cudaChannelFormatKindSignedNormalized8X1` to `16X4`, with the channels `cudaCreateChannelDesc<kind>()` gives each and with six others, over linear memory, pitched memory, a plane, layers of planes and levels, in point and linear filtering, element and normalized-float reads, normalized coordinates with wrap and a border, through [../texture/object_cases.cuh](../texture/object_cases.cuh): 471 lines. A line has what the calls answer and, for a texture that is made, the digest of 80 uint4 reads and the words of two of them.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a kinds.cu`), the same in two runs. What it shows: the rules of the unsigned ones ([texture_kind_unorm](../texture_kind_unorm/README.md)); the texels read as signed integers of 8 and 16 bits do in normalized-float mode, -128 and -32768 as -1.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Main does not compile it: the kinds are not declared there. Faults that must be noticed:

| Fault | Lines that change, of 471 |
|---|---|
| Each kind asks for another (`replay swap`: normalized kinds of the other sign, compressed and video kinds each other, 10-10-10-2 as unsigned) | 42 |
| Every place one further (`replay move`) | 36 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
