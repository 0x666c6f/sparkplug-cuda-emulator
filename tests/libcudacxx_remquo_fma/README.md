# `cuda::std::remquo` and `cuda::std::fma` of float in a kernel, with the bits of a GB10

`remquo_fma.cu` calls, in a kernel and for 8,192 rows: `cuda::std::remquo`, its value and its quotient, and `cuda::std::fma`. The inputs include zeros of both signs, infinities, NaNs, subnormals and the largest float, quotients of very different magnitudes, and sums that cancel.

- **Emulator change:** libcu++ takes `__builtin_remquof` and `__builtin_fmaf` for these. emu/cccl_math.h now routes them, as the 28 others, to the emulator's device functions in a kernel (emu/include/cuda/std/__cmath/remainder.h and fma.h). Before, the host's C library gave other quotient bits than a GB10 for about 2.7% of random pairs, and another NaN word than a GB10's 0x7FFFFFFF for fma.
- **GB10:** gate 2732, twice the same, every bit. **Python:** remquo's value is the exact remainder, its quotient has the sign and the low 3 bits of the nearest whole quotient (CUDA gives at least those), fma is rounded once from the exact value, and a NaN is 0x7FFFFFFF. On the host, the last word says every call has the C library's bits.
- **Control:** `-DFAULT_PRODUCT` rounds the product before the sum in place of fma, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a remquo_fma.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_remquo_fma_replay` holds the answers to gb10.txt, `libcudacxx_remquo_fma_faults` builds the program with each of -DFAULT_PRODUCT and requires that each misses them,
and `libcudacxx_remquo_fma_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
