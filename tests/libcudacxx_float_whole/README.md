# lrint, llrint, lround and llround of float in a kernel

`float_whole.cu` calls `cuda::std::lrint`, `llrint`, `lround` and `llround` of a float in a kernel, on 36 edge values and 8,156 random ones. The edges are signed zeros, subnormals, halves, the ends of long long and past them, the largest floats, infinities and NaNs. A last word says whether, on the host, each call has the C library's answer, as nvcc's host code has it.

- **Route:** for g++, libcu++ takes these from `__builtin_lrintf` and the 3 others, which are the host's. Past the range, the x86-64 ones (cvtss2si) give the least long long where a GB10 gives the nearest end. emu/include/cuda/std/__cmath/rounding_functions.h sends them to device_math.h in a kernel (emu/cccl_math.h). `__half` and `__nv_bfloat16` take the same functions.
- **GB10:** gate 3044, twice the same, every bit.
- **Python:** each word is also held to what CUDA says. lrint and llrint round a half to even, lround and llround round it away from zero. Past the range the answer is the nearest end, and for a NaN the least long long.
- **Control:** `-DFAULT_TRUNC` cuts llround toward zero, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a float_whole.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_float_whole_replay` holds the answers to gb10.txt, `libcudacxx_float_whole_faults` builds the program with -DFAULT_TRUNC and requires that it misses them,
and `libcudacxx_float_whole_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
