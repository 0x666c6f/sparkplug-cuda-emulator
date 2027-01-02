# `<cuda/access_property>` in a kernel and on the host

`access_property.cu` makes every `cuda::access_property` of libcu++ for 2,048 rows and reads its 64-bit L2 policy word (`operator uint64_t`), once in a kernel and once on the host. The forms: a fraction with `normal`, `streaming` or `persisting`, and with `normal` or `persisting` then `streaming`; an address range with each of 7 pairs of properties; `global`, `normal`, `streaming`, `persisting` and the default. The addresses are only encoded, never accessed.

- **Inputs:** fractions from 1e-7 to 1, with the edges of the 16 steps; totals from 1 byte to 2^32 - 1 at the steps of the block size; primary sizes from 1 byte to the total; addresses of 48 bits.
- **In a kernel** libcu++ asks the createpolicy instruction. A GB10 computes its words as docs/PTX_CREATEPOLICY.md says: the integer part of the fraction times 15.99f, and the block size by the run-time logarithm, the start cut to 7 bits.
- **On the host** libcu++ computes a range by its own formula, which does not cut the start to 7 bits, and a fraction is 0 (libcu++ asks for SM 80, and the host is not one). The two sides differ in most words, on a GB10 as here.
- **GB10:** gate 2425, twice the same, every bit. **Python:** every word is also held to both formulas.
- **Control:** `-DFAULT_KIND` makes a streaming range where a persisting one is asked for, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a access_property.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_access_property_replay` holds the answers to gb10.txt, `libcudacxx_cuda_access_property_faults` builds the program with each of -DFAULT_KIND and requires that each misses them,
and `libcudacxx_cuda_access_property_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
