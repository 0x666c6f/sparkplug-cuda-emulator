# Texture objects: destroy

[objects.cu](objects.cu) calls `cudaDestroyTextureObject` and the three `cudaGetTextureObject*Desc` on objects that are made, destroyed, zero and never made, also with null pointers to give back into, and on a new object after one is destroyed: 23 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a objects.cu`), the same in two runs. What it shows: `cudaDestroyTextureObject` answers success for any number. An object that is not there is `cudaErrorInvalidValue` for all three. With a null pointer, `cudaGetTextureObjectTextureDesc` answers `cudaErrorInvalidResourceHandle` before it looks at the object, `cudaGetTextureObjectResourceDesc` `cudaErrorInvalidValue`, and `cudaGetTextureObjectResourceViewDesc` success for an object that is there. Without a view a GB10 gives back bytes that change from run to run, so the line says only that they were written. A GB10 gives a destroyed number to the next object; the emulator does not, and no line shows the numbers of made objects.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. 11 of 23 lines are not those of a GB10 with the emulator of main. Faults that must be noticed:

| Fault | Lines that change, of 23 |
|---|---|
| `cudaErrorInvalidResourceHandle` answered as `cudaErrorInvalidValue` (`replay loose`) | 6 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
