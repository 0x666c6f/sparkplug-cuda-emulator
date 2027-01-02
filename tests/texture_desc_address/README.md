# Texture objects: address

[desc.cu](desc.cu) makes texture objects with addressMode: wrap, clamp, mirror, border and two values that are none of them, on x and on y apart, with normalizedCoords 0, 1 and 2, in arrays, pitched and linear memory, through [../texture/desc_cases.cuh](../texture/desc_cases.cuh): 324 cases. For each one a line has what `cudaCreateTextureObject`
answers and, when it makes the object, the digest of the `cudaTextureDesc` that `cudaGetTextureObjectTextureDesc` gives back and the digest of uint4 reads at 32 places, in and outside
the texels, with NaN and infinity. Its border colour counts only where an axis has the border: where none has, a GB10 gives back other numbers, which change from program to program.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a desc.cu`), the same in two runs. What it shows:
Linear memory has the address mode of x alone: one of y or z that is not a mode is not refused, and is given back as clamp. Arrays and pitched memory refuse it on every axis.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 324 |
|---|---|
| The address modes of x and y swapped, and point filtering for linear and back (`replay swap`) | 192 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 24 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
