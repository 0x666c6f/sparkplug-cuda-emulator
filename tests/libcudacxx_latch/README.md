# `cuda::std::latch` in a kernel

`latch.cu` puts three latches in global memory for each of 2 blocks of 256 threads. It holds `try_wait` before anyone counts down, and `count_down` with `wait`, after which every thread reads another thread's word. It also holds `arrive_and_wait`, `try_wait` of an open latch, and `count_down(2)` of a latch of twice the threads.

- **GB10:** gate 2360, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_ONE_STEP` counts down by one where two are asked for, so the latch never opens, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a latch.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_latch_replay` holds the answers to gb10.txt, `libcudacxx_latch_faults` builds the program with each of -DFAULT_ONE_STEP and requires that each misses them,
and `libcudacxx_latch_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
