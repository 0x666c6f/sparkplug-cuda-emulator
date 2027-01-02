# `cuda::std::adjacent_difference` over its own input, in a kernel (EMU-LCX-NUMERIC-ADJACENT-DIFFERENCE-IN-PLACE-AUDIT, 30 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels, with minus and with an operation of one's own. It reads each number before it writes there and keeps the one before, so the output may be the input. **Missing until now:** main and the queue have no test of it; `tests/cccl/algorithms.cu` has Thrust's function of that name, which is another one.

Ten types of 8 to 128 bits, both forms, 0 to 32 numbers, 1,056 rows each: 21,120 rows. The operation is 3 * now + 5 * before, so that the order of its arguments shows. The limits of the type are in; a signed type of 32 bits or more has only numbers whose difference fits, as another is undefined.

- **The emulator has every byte of a GB10** (gate 2087), and all are exact. No change of the emulator is needed.
- **The first number stays**, and each other one is less the **original** one before it, not the one just written.
- The iterator that comes back is the end, also for 0 numbers. The 64 bytes before the numbers and at least 64 behind them stay.
- **Controls:** `-DFAULT_PREDECESSOR` takes the one before after it was overwritten, and misses in 19,053 rows. `-DFAULT_FIRST` takes the first number from itself, so that it becomes 0, and misses in 17,275. Both counts are those that whole numbers give.
- Not here: floats, two ranges that overlap in part (undefined), and iterators that are no pointers.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Main 9ef9df30 was not tried here.


CTest: `libcudacxx_adjacent_difference_replay` holds the answers to gb10.txt, `libcudacxx_adjacent_difference_faults` builds the program with each of -DFAULT_FIRST, -DFAULT_PREDECESSOR and requires that each misses them,
and `libcudacxx_adjacent_difference_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
