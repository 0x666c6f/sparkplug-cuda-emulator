# `<cuda/memory>` in a kernel

`memory.cu` calls, in 2,048 threads, `align_up` and `align_down` for alignments from 1 to 256, `is_aligned`, `ptr_rebind`, `ptr_in_range`, `ranges_overlap` and `device::is_address_from`. It also calls `discard_memory` on a range of global memory in each block.

- **Pointers:** offsets in a region of 4 KiB per block, which the host checks is aligned to 512 bytes, so the offsets are the same on every machine. Ranges are half open: ranges that only touch do not overlap.
- **Address spaces:** a global, a shared and a local pointer, each asked for global, shared, constant and local, both `const void*` and `const volatile void*`: each is in its own space alone.
- **discard_memory** may drop only the whole 128-byte lines of its range, whose bytes are then undefined. Every byte outside them keeps its value, and a store after it is read back.
- **GB10:** gate 2425, twice the same, every bit. **Python:** every word is also held to what libcu++ documents.
- **Not here:** a pointer into a `__constant__` variable. A GB10 finds it in constant memory alone. The emulator knows constant memory only in a build that marks it with `tools/constant_memory.py`, which docs/CCCL.md does not do, and there it answers global (EMU-LCX-IS-ADDRESS-FROM-CONSTANT-01).
- **Control:** `-DFAULT_CLOSED` takes ranges that only touch to overlap, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a memory.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_memory_replay` holds the answers to gb10.txt, `libcudacxx_cuda_memory_faults` builds the program with each of -DFAULT_CLOSED and requires that each misses them,
and `libcudacxx_cuda_memory_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
