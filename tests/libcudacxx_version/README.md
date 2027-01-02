# `<cuda/std/version>` in a kernel and on the host

`version.cu` reads the 82 feature macros `__cccl_lib_*` that `<cuda/std/version>` of CCCL 3.5.0 can define, and `CCCL_VERSION` with its major, minor and patch numbers, once in a kernel and once on the host. A macro that is not defined counts as 0.

- **macros.txt** has the value of each for C++17: those of the header, 0 for the 12 of C++20 alone. Of the 7 that hang on a builtin of the compiler, nvcc 13.5 and the emulator's compiler both have 6 and neither has `is_virtual_base_of`.
- **GB10:** gate 2412, twice the same, every bit: the kernel and the host see the same values. **Python:** each answer is also held to macros.txt.
- **Control:** `-DFAULT_STALE` takes `__cccl_lib_saturation_arithmetic` away, as an older libcu++ would, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a version.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_version_replay` holds the answers to gb10.txt, `libcudacxx_version_faults` builds the program with each of -DFAULT_STALE and requires that each misses them,
and `libcudacxx_version_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
