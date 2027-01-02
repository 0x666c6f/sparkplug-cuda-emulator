# `<cuda/iterator>` in a kernel

`iterator.cu` uses, in 2,048 threads, the counting, constant, transform, zip, zip_transform, permutation, strided (by a run-time and by a compile-time stride), discard, tabulate_output, transform_output, transform_input_output and shuffle iterators of libcu++, and `zip_function`, each made by its `make_` function.

- **Values:** indexing, `+`, the difference of two iterators, reads through the input functors and writes through the output ones.
- **discard_iterator:** libcu++ 3.5 computes the difference of two as the right index less the left one, as its header says, so `(d + 9) - d` is -9, on a GB10 as here.
- **shuffle_iterator** of a `random_bijection` of 0..n-1 from `minstd_rand`, n from 1 to 64: the first eight values, held to the GB10 bit for bit. Python holds them to be a permutation: they differ, they are below n, and for n up to 32 they are all of 0..n-1.
- **GB10:** gate 2425, twice the same, every bit. **Python:** every other word is held to what libcu++ documents.
- **Control:** `-DFAULT_DIRECT` takes the index of the permutation iterator as it is, without the lookup, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a iterator.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_iterator_replay` holds the answers to gb10.txt, `libcudacxx_cuda_iterator_faults` builds the program with each of -DFAULT_DIRECT and requires that each misses them,
and `libcudacxx_cuda_iterator_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
