# `cuda::std::variant` in a kernel

`variant.cu` builds `variant<int8_t, int32_t, uint64_t, float, double>` from an index and the bits of a value, 2,048 pairs. It holds `index`, `visit`, `holds_alternative` and `get_if`. It compares across types with `==`, `<`, `!=` and `>=`, where order is first by index, then by value. It also holds `swap`, `emplace`, and a `visit` of two variants.

- **GB10:** gate 2340, twice the same, every bit.
- **Python:** every answer is also held to what C++ says, NaNs included: a NaN is not equal to itself, and not less than anything.
- **Control:** `-DFAULT_NO_SWAP` leaves both variants as they were, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a variant.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_variant_replay` holds the answers to gb10.txt, `libcudacxx_variant_faults` builds the program with each of -DFAULT_NO_SWAP and requires that each misses them,
and `libcudacxx_variant_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
