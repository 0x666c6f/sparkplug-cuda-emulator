# `cuda::std::partial_sum` over its own input, in a kernel (EMU-LCX-NUMERIC-PARTIAL-SUM-IN-PLACE-AUDIT, 30 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels, with plus and with an operation of one's own. It keeps the total and reads each number before it writes there, so the output may be the input. **Missing until now:** main and the queue have no test of it.

Ten types of 8 to 128 bits, both forms, 0 to 32 numbers, 1,056 rows each: 21,120 rows, 9,621 of them with numbers of both signs. The totals reach both limits of the type. Signed types of 32 bits or more have only numbers whose totals all fit, as others are undefined; the rest wrap. The operation is 3 * total + 5 * now, so that the order of its arguments shows.

- **The emulator has every byte of a GB10** (gate 2095), and all are exact. No change of the emulator is needed.
- The first number stays, and each other one becomes the total with it. The iterator that comes back is the end, also for 0 numbers. The 64 bytes before the numbers and at least 64 behind them stay.
- **Controls:** `-DFAULT_PREVIOUS` adds the original number before it, not the total, and misses in 19,063 rows. `-DFAULT_EXCLUSIVE` writes the total before each number, and misses in 20,291. Both counts are those that whole numbers give.
- Not here: floats, two ranges that overlap in part, and iterators that are no pointers.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Main 9ef9df30 was not tried here.


CTest: `libcudacxx_partial_sum_replay` holds the answers to gb10.txt, `libcudacxx_partial_sum_faults` builds the program with each of -DFAULT_EXCLUSIVE, -DFAULT_PREVIOUS and requires that each misses them,
and `libcudacxx_partial_sum_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
