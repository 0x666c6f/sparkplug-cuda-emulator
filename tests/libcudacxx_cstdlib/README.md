# `<cuda/std/cstdlib>` in a kernel

`cstdlib.cu` calls `abs`, `labs`, `llabs`, `div`, `ldiv` and `lldiv` on 2,048 rows of edge and random numbers, leaving out those whose result C++ does not define. It also calls `malloc`, `aligned_alloc(256, 512)` and `free` of the device heap: the memory is written, read back and given back, and the alignment is held, not the address.

- **Emulator change:** in device code libcu++'s `aligned_alloc` calls `__cuda_syscall_aligned_malloc`, which only the CUDA device runtime has, so a kernel that called it did not link. `emu/include/cuda/std/__cstdlib/aligned_alloc.h` gives it memory of the host's heap, aligned as asked; the emulator's device `free` gives it back.
- **GB10:** gate 2378, twice the same, every bit.
- **Python:** every word is also held to what C++ says: division truncates toward zero.
- **Control:** `-DFAULT_FLOOR` gives the floored remainder of Python where C++ truncates, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cstdlib.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cstdlib_replay` holds the answers to gb10.txt, `libcudacxx_cstdlib_faults` builds the program with each of -DFAULT_FLOOR and requires that each misses them,
and `libcudacxx_cstdlib_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
