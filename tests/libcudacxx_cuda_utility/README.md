# `<cuda/utility>` in a kernel

`utility.cu` calls `cuda::in_range(v, start, end)` for `int8_t` to `uint64_t`, `float` and `double`, 2,048 rows with the ends of each type, values on the bounds, and for floats signed zeros, infinities and NaNs. It also calls the four forms of `cuda::static_for`: `<N>`, `<T, start, end, step>` with an extra argument, `<T, N>`, and `<start, end, step>` counting down.

- **in_range** is `start <= v <= end` with both ends in, false when a float is NaN; libcu++ computes it without a comparison for unsigned types. Every row keeps `end >= start`, as libcu++ requires.
- **static_for** calls a functor for each index in turn, with the index as an `integral_constant` of the asked type, so a `static_assert` on it holds in each call.
- **GB10:** gate 2425, twice the same, every bit. **Python:** every word is also held to what libcu++ documents.
- **Control:** `-DFAULT_OPEN` leaves the end out, as in a half-open range, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a utility.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_utility_replay` holds the answers to gb10.txt, `libcudacxx_cuda_utility_faults` builds the program with each of -DFAULT_OPEN and requires that each misses them,
and `libcudacxx_cuda_utility_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
