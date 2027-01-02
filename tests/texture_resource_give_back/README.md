# Texture objects: resource give-back

[objects.cu](objects.cu) makes textures of an array, a mipmapped array, linear and pitched memory of float and half2 and an array of `UnsignedNormalized8X4`, with the bytes the resource does not use filled with 00, a5 and ff and flags of 0, 1 and 80000000, and gives the resource back into bytes of 00 and 5a: 55 lines with all 144 bytes, the pointer as `[same]` or `[other]`.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a objects.cu`), the same in two runs. What it shows: `cudaGetTextureObjectResourceDesc` writes all 144 bytes: the type and the fields of its part of the union as they were given, and zeros for the rest of the union, the padding and the flags. Pitched memory with a height of 0 comes back as linear memory of one pitch; it waits for the rules of pitched memory (EMU-TEXTURE-PITCH-HEIGHT-ZERO-GIVE-BACK-01) and is not here.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Main does not compile it: `cudaCreateChannelDesc<cudaChannelFormatKindUnsignedNormalized8X4>()` is not declared there. Faults that must be noticed:

| Fault | Lines that change, of 55 |
|---|---|
| What was given is given back as it was (`replay raw`), as the emulator of main did | 48 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
