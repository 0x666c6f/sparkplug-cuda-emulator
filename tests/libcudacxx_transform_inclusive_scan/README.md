# `cuda::std::transform_inclusive_scan` over its own input, in a kernel (EMU-LCX-NUMERIC-TRANSFORM-INCLUSIVE-SCAN-IN-PLACE-AUDIT, 30 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels. It reads and changes each number before it writes there, so the output may be the input. **Missing until now:** main and the queue have no test of it.

Ten types of 8 to 128 bits, 0 to 32 numbers, 1,056 rows for each of four forms, 42,240 in all. A number to start from is never 0.

| Form | Change of a number | Operation | Number to start from |
|---|---|---|---|
| plus | ~v | plus | of the type of the numbers |
| own | 7 * v + 1 | 3 * total + 5 * now | of the type of the numbers |
| wide | 0x10001 * v + 3 in 64 or 128 bits | one that brings the upper half of the total down | 64 bits, or 128 for numbers of 64 and 128 |
| none | as wide | as wide | not given |

- **The emulator has every byte of a GB10** (gate 2117), and all are as CUDA's header says. No change of the emulator is needed.
- Each number is changed once, and the total is not. The number to start from is not changed either. The iterator that comes back is the end. The 64 bytes before the numbers and at least 64 behind them stay.
- **CUDA differs from C++ where no number to start from is given:** its total has the type of the numbers, that of libstdc++ the type of the change. With 100, 100, 100 as `int8_t`, a change to `int` that doubles and an `int` output, libstdc++ gives 200, 400, 600 and CUDA -56, -112, 88. From an `int` 0 CUDA gives 200, 400, 600 too. 6,707 rows of the form "none" show it, on the GB10 as well; the emulator gives CUDA's answers, and `gb10.txt` is the reference.
- Where the sum of a signed type of 32 bits or more would not fit, C++ does not define it: those rows are not in.
- **Controls:** `-DFAULT_INIT` starts from 0, and misses in 30,720 rows, every one with a number, but none of the form "none". `-DFAULT_PLAIN` does not change the numbers, and misses in 40,960, every row with a number. `check.py --controls` works out both counts.
- Not here: floats, two ranges that overlap in part, and iterators that are no pointers.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Later commits were not tried here.


CTest: `libcudacxx_transform_inclusive_scan_replay` holds the answers to gb10.txt, `libcudacxx_transform_inclusive_scan_faults` builds the program with each of -DFAULT_INIT, -DFAULT_PLAIN and requires that each misses them,
and `libcudacxx_transform_inclusive_scan_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
