# `<cuda/std/algorithm>` in a kernel

`algorithm.cu` runs these algorithms on 2,048 rows of 16 `int32_t`: few distinct values, sorted, any bits, and permutations, some in reverse. They are `partial_sort` of all and `partial_sort_copy`, `rotate`, `unique`, `min_element`, `max_element`, `minmax_element`, `count`, `find`, `lower_bound`, `upper_bound`, `binary_search`, `is_sorted`, `all_of`, `any_of`, `none_of`, `lexicographical_compare`, `equal`, `next_permutation`, `clamp`, `adjacent_find`, `is_permutation`, `reverse` and `copy`. CCCL 3.5 has no public `sort` or `nth_element`, so `partial_sort` over all, and `partial_sort_copy` of the first k + 1, stand in for them.

- **GB10:** gate 2360, twice the same, every bit.
- **Python:** every word is also held to what C++ says.
- **Control:** `-DFAULT_UPPER` takes `lower_bound` for `upper_bound`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a algorithm.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_algorithm_replay` holds the answers to gb10.txt, `libcudacxx_algorithm_faults` builds the program with each of -DFAULT_UPPER and requires that each misses them,
and `libcudacxx_algorithm_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
