# `cuda::std::transform_exclusive_scan` over its own input, in a kernel (EMU-LCX-NUMERIC-TRANSFORM-EXCLUSIVE-SCAN-IN-PLACE-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels, with one overload. It reads and changes each number before it writes there, so the output may be the input. **Missing until now:** main and the queue have no test of it.

Ten types of 8 to 128 bits, 0 to 32 numbers, 1,056 rows for each of three forms, 31,680 in all. The number to start from is never 0.

| Form | Change of a number | Operation | Number to start from |
|---|---|---|---|
| plus | ~v | plus | of the type of the numbers |
| own | 7 * v + 1 | 3 * total + 5 * now | of the type of the numbers |
| wide | 0x10001 * v + 3 in 64 or 128 bits | one that brings the upper half of the total down | 64 bits, or 128 for numbers of 64 and 128 |

- **The emulator has every byte of a GB10** (gate 2138), and all are exact. No change of the emulator is needed.
- **The first number becomes the one to start from, not changed.** Each other one is the total of the changed numbers before it, and the last number is in no total. With 0 numbers nothing is written.
- The iterator that comes back is the end. The 64 bytes before the numbers and at least 64 behind them stay.
- CUDA works out the total with the last number too, and drops it. For a signed type of 32 bits or more that one has to fit as well, or C++ does not define it: such rows are not in.
- **Controls:** `-DFAULT_PLAIN` does not change the numbers, and misses in 29,760 rows, every one with two numbers or more. `-DFAULT_INIT` starts from 0: 30,720, every row that has a number. `-DFAULT_INCLUSIVE` has each number in its own total: 30,634. `check.py --controls` works out the three counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert`: no change of the numbers and a start from 0 give the bytes of the first two controls; a write before the read misses in 29,748 rows, and an iterator one short in 30,720.
- Not here: floats, two ranges that overlap in part, and iterators that are no pointers.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Later commits were not tried here.


CTest: `libcudacxx_transform_exclusive_scan_replay` holds the answers to gb10.txt, `libcudacxx_transform_exclusive_scan_faults` builds the program with each of -DFAULT_INCLUSIVE, -DFAULT_INIT, -DFAULT_PLAIN and requires that each misses them,
and `libcudacxx_transform_exclusive_scan_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
