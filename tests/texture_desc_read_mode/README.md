# Texture objects: read mode

[desc.cu](desc.cu) makes texture objects with readMode: element type, normalized float and two values that are neither, on all eight kinds of texels with one, two and four channels, in arrays, linear and pitched memory, through [../texture/desc_cases.cuh](../texture/desc_cases.cuh): 288 cases. For each one a line has what `cudaCreateTextureObject`
answers and, when it makes the object, the digest of the `cudaTextureDesc` that `cudaGetTextureObjectTextureDesc` gives back and the digest of uint4 reads at 32 places, in and outside
the texels, with NaN and infinity. Its border colour counts only where an axis has the border: where none has, a GB10 gives back other numbers, which change from program to program.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a desc.cu`), the same in two runs. What it shows:
A read mode that is neither 0 nor 1 makes the object for every kind of texel: whole numbers of 8 and 16 bits read as normalized floats, floats and 32-bit words as they are, and `cudaGetTextureObjectTextureDesc` gives back the mode that is used (1, or 0 for floats and 32-bit words). Only `cudaReadModeNormalizedFloat` itself is refused for floats and 32-bit words (`cudaErrorInvalidNormSetting`).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 288 |
|---|---|
| The address modes of x and y swapped, and point filtering for linear and back (`replay swap`) | 270 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 144 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
