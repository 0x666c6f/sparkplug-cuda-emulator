# `cuda::std::accumulate` in a kernel, both overloads (EMU-LCX-NUMERIC-ACCUMULATE-OVERLOAD-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has two overloads for kernels. **Missing until now:** main and the queue have no test of either.

Ten types of 8 to 128 bits, 0 to 32 numbers, 528 rows for each of six forms, 31,680 in all, 960 with no number. The number to start from is never 0.

| Form | Call | Operation | Type of the total |
|---|---|---|---|
| circle | own operation | total + now + total * now | of the numbers |
| own | own operation | 3 * total + 5 * now | of the numbers |
| wide | own operation | total + now + total * now | 64 bits, or 128 for numbers of 64 and 128 |
| plus | default | plus | of the numbers |
| plus-wide | default | plus | as wide |
| plus-narrow | default | plus | half as wide as the numbers, 8 bits at least |

- **The emulator has every byte of a GB10** (gate 2178), from the installed package after a move, Release with -O2 and Debug with -O0, main eacf249e. All are exact. No change of the emulator is needed.
- **Reference used again:** the inputs of the first five forms are those of `reduce` (gate 2154), and the 50 digests of the two GB10 runs are the same. plus-narrow is new.
- **With no number** the result is the number to start from. The numbers and the bytes around the result stay.
- **The type of the number to start from is that of the total**, as C++ asks, also where it is narrower than the numbers: three times 2000000000 as `int64_t` from an `int` 0 gives 1705032704. From an `int64_t` 0 it is 6000000000.
- **The order** is from the first number to the last, as C++ asks here.
- Sums that C++ does not define are not in.
- **Controls**, the same counts in Release and Debug: `-DFAULT_OPERATION` puts plus for the own operation and total + now + total * now for plus, and misses in 30,063 rows. `-DFAULT_INIT` starts from 0: 28,455, with all 960 empty rows. `check.py --controls` works out both counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert` of the values, are all rejected: minus for plus (14,738 rows), plus for the own operation (15,114), its arguments exchanged (5,093), 0 for an empty range in each overload (480 and 480).
- Not here: floats, and iterators that are no pointers.


CTest: `libcudacxx_accumulate_replay` holds the answers to gb10.txt, `libcudacxx_accumulate_faults` builds the program with each of -DFAULT_INIT, -DFAULT_OPERATION and requires that each misses them,
and `libcudacxx_accumulate_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
