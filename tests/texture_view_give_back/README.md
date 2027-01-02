# Texture objects: view give-back

[objects.cu](objects.cu) makes textures of a plane, levels, layers, linear and pitched memory without a view and with 11 views of other formats, sizes, depths, levels, layers and reserved words, gives the view back and reads them: 60 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a objects.cu`), the same in two runs. What it shows: a view that is taken is given back as it was, with zeros for its reserved words. A view of linear or pitched memory is not looked at; then, and without a view, a GB10 gives back bytes that change from run to run (the line says `written`). A view of another width, height or depth, of levels beyond those of an array, of layers of a plane or of a format that is not there is `cudaErrorInvalidValue`.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. The emulator of main gives the same lines: this adds the test. Faults that must be noticed:

| Fault | Lines that change, of 60 |
|---|---|
| What was given is given back as it was (`replay raw`), as the emulator of main did | 3 |
| Every place one further (`replay move`) | 38 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
