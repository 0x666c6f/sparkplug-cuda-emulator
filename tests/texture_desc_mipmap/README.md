# Texture objects: mipmap

[desc.cu](desc.cu) makes texture objects with mipmapFilterMode (point, linear, 2), mipmapLevelBias, minMipmapLevelClamp and maxMipmapLevelClamp at their edges (negative, past the levels, NaN, infinities, the lowest over the highest), in mipmapped arrays and in arrays, through [../texture/desc_cases.cuh](../texture/desc_cases.cuh): 735 cases. For each one a line has what `cudaCreateTextureObject`
answers and, when it makes the object, the digest of the `cudaTextureDesc` that `cudaGetTextureObjectTextureDesc` gives back and the digest of uint4 reads at 32 places, in and outside
the texels, with NaN and infinity. Its border colour counts only where an axis has the border: where none has, a GB10 gives back other numbers, which change from program to program.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a desc.cu`), the same in two runs. What it shows:
`mipmapFilterMode` 2 is refused; biases and clamps of every value make the object and come back as they were set.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 735 |
|---|---|
| The address modes of x and y swapped, and point filtering for linear and back (`replay swap`) | 490 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 0 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
