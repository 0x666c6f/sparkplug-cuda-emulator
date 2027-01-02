# `<cuda/std/ctime>` in a kernel

`ctime.cu` calls `clock`, `time`, `timespec_get` and `difftime` in 2,048 threads, and checks the types of `clock_t`, `time_t` and `timespec`.

- **Clock and time:** `clock()` does not go back over a loop; `time(&v)` returns what it stores; `timespec_get(&ts, TIME_UTC)` returns `TIME_UTC`, nanoseconds below 10^9 and the seconds of `time` or one more; another base and a null `timespec` give 0 and leave the `timespec` as it was.
- **Which seconds:** in device code `time` and `timespec_get` read the global timer, and that of a GB10 is not the calendar: it is the host's `CLOCK_MONOTONIC` and some seconds more (14.13 s on the Spark of the capture, the same in three readings). The emulator's global timer is `CLOCK_MONOTONIC`. Each thread holds `time` to the host's monotonic seconds before the launch, from 2 s less to 600 s more.
- **difftime** of 2,048 pairs, edges such as 2^53 + 1 among them: the difference as a `double`, every bit.
- **GB10:** gate 2403, twice the same, every bit. **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_SWAP` gives `difftime` its arguments the other way round, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a ctime.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_ctime_replay` holds the answers to gb10.txt, `libcudacxx_ctime_faults` builds the program with each of -DFAULT_SWAP and requires that each misses them,
and `libcudacxx_ctime_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
