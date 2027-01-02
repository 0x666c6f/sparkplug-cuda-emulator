# `cuda::std::counting_semaphore` and `binary_semaphore` in a kernel

`semaphore.cu` gives each of 2 blocks of 256 threads a `counting_semaphore<4>`, through which every thread passes. It holds that at most 4 threads are inside at once and that all of them get through. Then one thread holds `try_acquire` until none is left, `release`, `acquire` and a sequence of `try_acquire` and `release`. It holds the same for a `binary_semaphore`.

- **GB10:** gate 2365, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_KEEP` lets thread 0 keep its count, so one fewer is left, and misses.
- **Not here:** 256 threads of a block that take a `binary_semaphore` as a lock do not finish on a GB10 (gate 2364, a 20-second limit), while the emulator finishes. A release above `max()` is undefined and is not called.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a semaphore.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_semaphore_replay` holds the answers to gb10.txt, `libcudacxx_semaphore_faults` builds the program with each of -DFAULT_KEEP and requires that each misses them,
and `libcudacxx_semaphore_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
