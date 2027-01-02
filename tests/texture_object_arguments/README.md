# Texture objects: arguments

[objects.cu](objects.cu) calls `cudaCreateTextureObject` for each of the four resource types with null pointers, flags, resource types that are not there, null handles, views and texture fields it does not take, alone and two at a time: 148 lines, each with what it answers and whether the object it was given is left, made or set to zero.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a objects.cu`), the same in two runs. What it shows: a null resource is `cudaErrorInvalidValue`, then a null texture descriptor `cudaErrorInvalidResourceHandle` (also with a null object), then a null object and a resource type that is not there `cudaErrorInvalidValue`. A null array or mipmapped array is `cudaErrorInvalidResourceHandle`, before the fields of the texture; a null pointer of memory is `cudaErrorInvalidValue`. The flags of the resource are not looked at. A view of format `cudaResViewFormatNone` of an array sets the object to zero; other errors leave it.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. 38 of 148 lines are not those of a GB10 with the emulator of main. Faults that must be noticed:

| Fault | Lines that change, of 148 |
|---|---|
| `cudaErrorInvalidResourceHandle` answered as `cudaErrorInvalidValue` (`replay loose`) | 32 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
