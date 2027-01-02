# Texture objects: border

[desc.cu](desc.cu) makes texture objects with borderColor with zeros of both signs, NaN, infinities, a large number, numbers that the texels do not hold and a subnormal, on all eight kinds of texels with four channels, each read mode and filter, in arrays and pitched memory, through [../texture/desc_cases.cuh](../texture/desc_cases.cuh): 512 cases. For each one a line has what `cudaCreateTextureObject`
answers and, when it makes the object, the digest of the `cudaTextureDesc` that `cudaGetTextureObjectTextureDesc` gives back and the digest of uint4 reads at 32 places, in and outside
the texels, with NaN and infinity. Its border colour counts only where an axis has the border: where none has, a GB10 gives back other numbers, which change from program to program.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a desc.cu`), the same in two runs. What it shows:
Every border colour makes the object and comes back as it was set.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 512 |
|---|---|
| The address modes of x and y swapped, and point filtering for linear and back (`replay swap`) | 448 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 0 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
