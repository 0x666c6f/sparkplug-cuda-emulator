# `cuda::std::inplace_vector` in a kernel

`inplace_vector.cu` fills `inplace_vector<int32_t, 8>` with 0 to 8 values, 2,048 rows. Then it calls `try_push_back`, which is empty only when the vector is full (CCCL 3.5 returns an `optional<int32_t&>`), and `insert` where there is room. Then it calls `erase`, and `resize` with a value. It holds `size`, `empty`, `front`, `back`, every element, comparison with a copy, `pop_back` and `<`.

- **GB10:** gate 2360, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_ERASE_NEXT` erases the next element, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a inplace_vector.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_inplace_vector_replay` holds the answers to gb10.txt, `libcudacxx_inplace_vector_faults` builds the program with each of -DFAULT_ERASE_NEXT and requires that each misses them,
and `libcudacxx_inplace_vector_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
