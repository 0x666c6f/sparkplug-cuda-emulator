# `<cuda/std/numbers>` in a kernel

`numbers.cu` reads the 13 constants (`e`, `log2e`, `log10e`, `pi`, `inv_pi`, `inv_sqrtpi`, `ln2`, `ln10`, `sqrt2`, `sqrt3`, `inv_sqrt3`, `egamma` and `phi`) in a kernel. It takes `double` by name and through the `_v` templates, and `float` through the `_v` templates and through a volatile copy. That makes 52 words.

- **GB10:** gate 2340, twice the same, every bit.
- **Python:** each constant is worked out to 60 digits with `decimal` and rounded once to nearest, ties to even, to FP32 and FP64. All 52 words are the nearest value.
- **Control:** `-DFAULT_SWAP` swaps `inv_pi` and `inv_sqrtpi`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a numbers.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_numbers_replay` holds the answers to gb10.txt, `libcudacxx_numbers_faults` builds the program with each of -DFAULT_SWAP and requires that each misses them,
and `libcudacxx_numbers_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
