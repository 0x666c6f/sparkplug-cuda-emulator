# `cuda::std::midpoint` of whole numbers and pointers in a kernel, with the answers of a GB10

`midpoint.cu` calls `cuda::std::midpoint` in a kernel for the ten types of 8 to 128 bits, and for pointers to a type of three bytes: 16,384 pairs of each, in both orders, 22 cases and 360,448 answers. The first 256 pairs are all pairs of 16 values: beside 0, beside the top bit (the smallest and the largest signed number), and the two quarters. The rest are random. The kernel makes the pairs, so `check.py --inputs IN` only names them, and the program refuses another name.

- **GB10:** gate 1904, CUDA 13.5, twice the same, every bit: `gb10.txt` holds the SHA-256 of each case. This source, which takes `IN OUT`, gave the same 22 digests in gates 3918 and 3919, and in gate 3921 refused an IN with another name.
- **Python:** every answer is also the exact one: half-way, and a half goes to the first argument, so `midpoint(INT_MIN, INT_MAX)` is -1 and `midpoint(INT_MAX, INT_MIN)` is 0.
- **Control `-DFAULT_ORDER`** rounds to the second argument: all 22 cases miss, in the extreme pairs with an odd difference.
- **Control `-DFAULT_SIGNED`** takes the difference in the type itself, so it wraps: the 20 cases of whole numbers miss, for signed types only where the difference does not fit, which needs mixed signs.
- Not here: `midpoint` of floats.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a midpoint.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT`.

CTest: `libcudacxx_midpoint_replay` holds the answers to gb10.txt, `libcudacxx_midpoint_faults` builds the program with each of -DFAULT_ORDER and -DFAULT_SIGNED and requires that each misses them, and `libcudacxx_midpoint_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
