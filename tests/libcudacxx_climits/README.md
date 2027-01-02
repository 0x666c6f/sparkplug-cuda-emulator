# The macros of `<cuda/std/climits>` in a kernel

`climits.cu` reads 16 macros of `<cuda/std/climits>` in a kernel, as 8-byte words: integer values as they are, and the bits of floating-point ones.

- **GB10:** gate 2378, twice the same, every bit.
- **Python:** every value is also held to what C++ and IEEE 754 give on a GB10 and a 64-bit host.
- **Not here:** the sign of `char` (CHAR_MIN, CHAR_MAX) is the host's: unsigned on AArch64, signed on x86-64; MB_LEN_MAX is the C library's. They differ between the AArch64 and x86-64 hosts of the emulator.
- **Control:** `-DFAULT_OFF` adds one to INT_MAX, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a climits.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_climits_replay` holds the answers to gb10.txt, `libcudacxx_climits_faults` builds the program with each of -DFAULT_OFF and requires that each misses them,
and `libcudacxx_climits_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
