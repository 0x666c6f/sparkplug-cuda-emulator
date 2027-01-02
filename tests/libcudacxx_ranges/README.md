# The views of `<cuda/std/ranges>` in a kernel

`ranges.cu` builds views on 2,048 rows of 16 `int32_t`, with a count and a bound for each row. The views are `iota`, `take`, `drop`, `filter`, `transform`, `reverse`, `take_while`, `drop_while`, `single`, `repeat`, `counted`, `subrange`, `zip` with `iota`, and a chain of `drop | take | reverse | transform`. It also holds `ranges::size` and `ranges::empty`. Each view is held by a fold of the elements it gives, and `filter` also by their count.

- **GB10:** gate 2378, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_FORWARD` gives the range forward where `reverse` is asked for, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a ranges.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_ranges_replay` holds the answers to gb10.txt, `libcudacxx_ranges_faults` builds the program with each of -DFAULT_FORWARD and requires that each misses them,
and `libcudacxx_ranges_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
