# Sparse and deferred-mapping CUDA arrays: `cudaArrayGetSparseProperties`, `cudaMipmappedArrayGetSparseProperties`, `cudaArrayGetMemoryRequirements`, `cudaMipmappedArrayGetMemoryRequirements`

[sparse.cu](sparse.cu) makes arrays with `cudaMalloc3DArray` of 1, 2, 4, 8 and 16 bytes a texel (`unsigned char`, `unsigned short`, `float`, `ushort2`, `uchar4`, `float2`, `float4`) in 8 shapes (1D, 2D, 3D, of sides that are and are not powers of two, with 6 faces for a cubemap), with `cudaArraySparse`, `cudaArrayDeferredMapping` and the other flags, and mipmapped arrays with 1, 3 and 20 levels. Of each array it asks the sparse properties and the memory requirements, and of a mipmapped array those of its first level too. Then the errors: null outputs, arrays and mipmapped arrays, and devices that are not. Last, what a sparse array without mapped memory does with a copy to it, a copy from it, a texture object and 4 reads of it, and `cudaArrayGetInfo` and `cudaFreeArray` of both kinds. 3,159 lines: the number, what is asked and the answers; an output is filled with 0x5a before each call.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a sparse.cu`), the same in two runs. What it shows:

- **Which arrays there are.** A sparse array is not 1D, a cubemap or for surfaces, and not also deferred-mapping; layered and gather ones are. A deferred-mapping array may be anything else. Mipmapped arrays follow the same rules.
- **The answers.** Only a sparse array (or mipmapped array) has sparse properties, and only a deferred-mapping one requirements; the rest answer `cudaErrorInvalidValue` (1), as do a level of a mipmapped array, null outputs and null arrays. With an error, the output is set to 0. The device is not asked: -1, 1 and 7 give the answers of device 0.
- **The size.** A level is laid out in blocks of 64 bytes by 8 rows. A 2D level has up to 16 of them in y, as many as its height needs (2^min(lg(ceil(h/8)), 4)), a 3D level up to 16 slices in z (2^min(lg(d), 4)). A level starts at a whole block of blocks, a layer (or face) at one of the first level, and the size is rounded up to 64 KB pages. The alignment is always 65,536.
- **The tile** is 64 KB: 256x256, 256x128, 128x128, 128x64, 64x64 texels in a plane, 64x32x32, 32x32x32, 32x32x16, 32x16x16, 16x16x16 in a volume, for 1 to 16 bytes. The mip tail begins at the first level that is smaller than a tile in a side. If that is the first level, the whole array is one tail (`cudaArraySparsePropertiesSingleMipTail`) of the size of its requirements. If no level is, the tail is empty and begins after the last level (at 0 for an array that is not mipmapped). Else its size is that of its levels of one layer, in 64 KB pages.
- **Before mapping.** A copy to a sparse array and from it returns 0, and what comes back is 0; a texture of it is made and reads 0. A copy or a texture of a deferred-mapping array without memory returns 719 (`cudaErrorLaunchFailure`) on a GB10 and ends the context, so sparse.cu does not do it.

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 3,159 |
|---|---|
| A tile twice as wide (`replay tile`) | 168 |
| The requirements asked of the device, which must be device 0 (`replay device`) | 5 |
| An answer with an error leaves the output as it was (`replay kept`) | 1,234 |

The emulator has no `cudaMemMapArrayAsync`, so no memory of a sparse or deferred-mapping array is ever mapped: a sparse array stays as the GB10 has it before mapping, and a copy or a texture of a deferred-mapping array stops with a message. check.py asks for the three messages. [installed.py](installed.py) does the same with an emulator that is installed and moved.
