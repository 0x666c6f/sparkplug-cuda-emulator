# min and max of two numbers of different types up to an int

`min(short, unsigned)`, `max(unsigned char, int)` and the like take CUDA's functions for `int` and `unsigned` by the rules of C++: beside an `unsigned` number the other one becomes `unsigned` too, otherwise both become `int`.

| Call | Answer | |
|---|---|---|
| `min((short)-1, 1u)` | 1, `unsigned` | -1 is 4294967295 there |
| `max((short)-1, 1u)` | 4294967295, `unsigned` | |
| `min((signed char)-1, (unsigned short)2)` | -1, `int` | |
| `max((unsigned char)200, -5)` | 200, `int` | |

`mixed.h` has the 112 calls, both functions for each two of `bool`, `signed char`, `unsigned char`, `char`, `short`, `unsigned short`, `int` and `unsigned`, and 32 numbers of each type: limits, their neighbors and some between.
For each of the 1,024 pairs it takes the answer, and the size and sign of its type. `golden.txt` has the digest of a GB10's words for each call. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a` gave the same. `capture.cu`
made them.

```sh
python3 -IB tests/min_max_mixed/check.py            # this tree
python3 -IB tests/min_max_mixed/check.py PREFIX     # the include directory of an installed package
bash tests/min_max_mixed/installed.sh BUILD CONFIG PACKAGE_INCLUDE  # installs the package of a build, moves it, and does the same with its headers
nvcc -std=c++17 -arch=sm_121a tests/min_max_mixed/capture.cu -o capture
gpuq run --owner emu-device-math --class gate -- ./capture  # 8,192 bytes for each call
```

The check needs g++ and the headers alone. It builds as Debug and as Release, with `device_math.h` behind `cuda_emu.h` and before it, and with `cuda_emu.h` alone, which has only `min` for two types. `char` has no sign there
(`-funsigned-char`), as on the GB10's host. The controls are copies of the headers that compare a narrow number and an `unsigned` one as `int`, or give the `min` of two narrow types the first type. Each has to be refused for
exactly the calls that it changes.
