# `cuda::std::inclusive_scan` with an operation and no number to start from, in a kernel (EMU-LCX-INCLUSIVE-SCAN-OPERATION-ONLY-01, 30 December 2026)
**What was missing:** the test of gate 2104 never calls `inclusive_scan(first, last, result, op)` itself, only the form without an operation, which goes through it with plus. A header that leaves the operation out there and adds passes all 42,240 rows of that test. This one calls it over its own input: ten types of 8 to 128 bits, 0 to 32 numbers, two operations, 1,056 rows each, 21,120 in all.

| Operation | Takes and gives |
|---|---|
| own: 3 * total + 5 * now | the type of the numbers |
| fold: brings the upper half of the total down | 64 bits, or 128 for numbers of 64 and 128 |

- **The emulator has every byte of a GB10** (gate 2126), and all are exact. No change of the emulator is needed.
- The first number stays and does not go through the operation. The total has the type of the numbers between them, also where the operation gives a wider one. The iterator that comes back is the end. The 64 bytes before the numbers and at least 64 behind them stay.
- **Control `-DFAULT_PLUS`** leaves the operation out: misses in 19,744 rows. **Control `-DFAULT_ZERO`** starts from 0, so that the first number goes through the operation: 17,170. `check.py --controls` works out both counts.
- **The header of the finding**, with `plus<>()` for `__b` in the overload with an operation alone, was tried on the CPU: this source does not compile with it, for its `static_assert`. Without that line it runs and gives the bytes of `FAULT_PLUS`.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Later commits were not tried here.


CTest: `libcudacxx_inclusive_scan_operation_replay` holds the answers to gb10.txt, `libcudacxx_inclusive_scan_operation_faults` builds the program with each of -DFAULT_PLUS, -DFAULT_ZERO and requires that each misses them,
and `libcudacxx_inclusive_scan_operation_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
