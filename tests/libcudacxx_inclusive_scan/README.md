# `cuda::std::inclusive_scan` over its own input, in a kernel (EMU-LCX-NUMERIC-INCLUSIVE-SCAN-IN-PLACE-AUDIT, 30 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels. It keeps the total and reads each number before it writes there, so the output may be the input. **Missing until now:** main and the queue have no test of it. Those that name an `inclusive_scan` have Thrust's or that of cooperative groups.

Ten types of 8 to 128 bits, 0 to 32 numbers, 1,056 rows for each of four forms, 42,240 in all:

| Form | Operation | Number to start from |
|---|---|---|
| plus | `cuda::std::plus<>` | of the type of the numbers |
| own | 3 * total + 5 * now | of the type of the numbers |
| wide | one that brings the upper half of the total down | 64 bits, or 128 for numbers of 64 and 128 |
| none | plus | not given |

- **The emulator has every byte of a GB10** (gate 2104), and all are exact. No change of the emulator is needed.
- **The number to start from** is in each total, also in the first. With 0 numbers nothing is written. **Its type is the type of the total:** with a wider one the upper bits are kept between the numbers, and only what is written is cut.
- The iterator that comes back is the end. The 64 bytes before the numbers and at least 64 behind them stay.
- Where the sum of a signed type of 32 bits or more would not fit, C++ does not define it: those rows are not in.
- **Controls:** `-DFAULT_INIT` starts from 0 whatever was given, and misses in 27,315 rows, none of them of the form without such a number. `-DFAULT_NARROW` keeps the total in the type of the numbers, and misses in 8,192, all of the wide form. `check.py --controls` works out both counts.
- Not here: floats, two ranges that overlap in part, and iterators that are no pointers.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Main 9ef9df30 was not tried here.


CTest: `libcudacxx_inclusive_scan_replay` holds the answers to gb10.txt, `libcudacxx_inclusive_scan_faults` builds the program with each of -DFAULT_INIT, -DFAULT_NARROW and requires that each misses them,
and `libcudacxx_inclusive_scan_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
