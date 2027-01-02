# `cuda::std::barrier` in a kernel

`barrier.cu` puts a `barrier` with a completion function in global memory for each of 2 blocks of 256 threads. One thread constructs it in place. It runs three phases in which each thread writes a word, waits, and reads a neighbour's word with the number of finished phases. It then holds `arrive` with `wait` on its token, and `arrive_and_drop` by half the threads, after which the next phase waits for the other half alone. Every word is the same whatever order the threads run in.

- **GB10:** gate 2360, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_COMPLETION` counts each phase twice, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a barrier.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_barrier_replay` holds the answers to gb10.txt, `libcudacxx_barrier_faults` builds the program with each of -DFAULT_COMPLETION and requires that each misses them,
and `libcudacxx_barrier_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
