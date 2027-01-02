# `<cuda/annotated_ptr>` in a kernel

`annotated_ptr.cu` reads and writes through `cuda::annotated_ptr` in 2,048 threads: with `global`, `normal`, `streaming` and `persisting`, with a run-time `access_property` from a fraction and from an address range, and in shared memory with `shared`.

- **Operators:** `[]`, `*`, `->`, the difference of two, `bool`, `get()`, and the conversion of a property known at compile time to `annotated_ptr<T, access_property>`. Also `associate_access_property`, which returns its pointer, and `apply_access_property`, which changes no value.
- **memcpy_async:** the four overloads that take an annotated pointer: from an annotated source and to an annotated shared destination, by each thread and by the whole block, all on one `cuda::barrier`.
- **Stores:** 8 words of each thread go out through a `streaming` pointer.
- **GB10:** gate 2425, twice the same, every bit. **Python:** every word is also held to the memory that it reads: a property changes where a word may stay in L2, never its value.
- **Control:** `-DFAULT_NEIGHBOUR` reads the words that `memcpy_async` copied for the next thread, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a annotated_ptr.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_annotated_ptr_replay` holds the answers to gb10.txt, `libcudacxx_cuda_annotated_ptr_faults` builds the program with each of -DFAULT_NEIGHBOUR and requires that each misses them,
and `libcudacxx_cuda_annotated_ptr_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
