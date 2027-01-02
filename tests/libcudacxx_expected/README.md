# `cuda::std::expected` in a kernel

`expected.cu` builds `expected<int32_t, uint16_t>` with a value or an error, 2,048 rows. It holds `has_value`, `operator bool`, `value_or` and `error`. It holds the four monadic functions `and_then`, `transform`, `or_else` and `transform_error`. It holds comparisons with a value, with an `unexpected` and with another `expected`, and assignment of an `unexpected`. CCCL 3.5 has no `error_or`.

- **GB10:** gate 2340, twice the same, every bit.
- **Python:** every answer is also held to what C++ says.
- **Control:** `-DFAULT_TRANSFORM_VALUE` changes the value where `transform_error` should change the error, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a expected.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_expected_replay` holds the answers to gb10.txt, `libcudacxx_expected_faults` builds the program with each of -DFAULT_TRANSFORM_VALUE and requires that each misses them,
and `libcudacxx_expected_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
