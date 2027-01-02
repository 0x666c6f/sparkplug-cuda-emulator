# `cuda::std::initializer_list` in a kernel

`initializer_list.cu` passes lists of 0, 1, 5 and 8 values to device functions, 2,048 rows. It walks them forward and with `rbegin` and `rend`, and holds `size`, `empty`, and `min`, `max` and `minmax` of a list.

- **GB10:** gate 2378, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_FIRST` takes the first element of the list where the largest is asked for, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a initializer_list.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_initializer_list_replay` holds the answers to gb10.txt, `libcudacxx_initializer_list_faults` builds the program with each of -DFAULT_FIRST and requires that each misses them,
and `libcudacxx_initializer_list_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
