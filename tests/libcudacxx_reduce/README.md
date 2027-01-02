# `cuda::std::reduce` in a kernel, each overload (EMU-LCX-NUMERIC-REDUCE-OVERLOAD-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has three overloads for kernels. **Missing until now:** main and the queue have no test of any.

Ten types of 8 to 128 bits, 0 to 32 numbers, 528 rows for each of six forms, 31,680 in all, 960 with no number. A number to start from is never 0.

| Form | Call | Operation | Type of the total |
|---|---|---|---|
| circle | `reduce(first, last, init, op)` | a + b + a * b, in any order the same | of the numbers |
| own | `reduce(first, last, init, op)` | 3 * total + 5 * now | of the numbers |
| wide | `reduce(first, last, init, op)` | a + b + a * b | 64 bits, or 128 for numbers of 64 and 128 |
| plus | `reduce(first, last, init)` | plus | of the numbers |
| plus-wide | `reduce(first, last, init)` | plus | as wide |
| none | `reduce(first, last)` | plus | of the numbers, from 0 |

- **The emulator has every byte of a GB10** (gate 2154), from the installed package after a move, Release with -O2 and Debug with -O0, main e3a88e74. All are exact. No change of the emulator is needed.
- **With no number** the result is the number to start from, or 0 where none is given.
- **The type of the result** is that of the number to start from; a `static_assert` holds it for each call. The numbers and the bytes around the result stay.
- **The order:** CUDA goes from the first number to the last. C++ leaves it open, so the form "own" holds what CUDA 13.5 does, not what a program may count on.
- Where the sum of a signed type of 32 bits or more would not fit, C++ does not define it: those rows are not in.
- **Controls**, the same counts in Release and Debug: `-DFAULT_PLUS` takes plus for the operation, and misses in 15,114 rows of the three forms that have one. `-DFAULT_INIT` starts from 0: 23,177, with 800 of the 800 empty rows that have a number to start from. `check.py --controls` works out both counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert` of the values, are all rejected: plus for the operation (15,114 rows), 0 for the start in the form with plus (10,560), the arguments of the operation exchanged (5,093), 0 for an empty range (800), 1 for the start where none is given (5,280).
- Not here: floats, and iterators that are no pointers.


CTest: `libcudacxx_reduce_replay` holds the answers to gb10.txt, `libcudacxx_reduce_faults` builds the program with each of -DFAULT_INIT, -DFAULT_PLUS and requires that each misses them,
and `libcudacxx_reduce_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
