# `cuda::std::transform_reduce` in a kernel, each overload (EMU-LCX-NUMERIC-TRANSFORM-REDUCE-OVERLOAD-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has three overloads for kernels. **Missing until now:** main and the queue have no test of any.

Ten types of 8 to 128 bits, 0 to 32 numbers, 528 rows for each of seven forms, 36,960 in all, 1,120 with no number. The number to start from is never 0.

| Form | Call | Change | Reduction | Type of the total |
|---|---|---|---|---|
| one-circle | one list, own steps | 7 * a + 1 | a + b + a * b, in any order the same | of the numbers |
| one-own | one list, own steps | 7 * a + 1 | 3 * total + 5 * now | of the numbers |
| one-wide | one list, own steps | 7 * a + 1, wide | a + b + a * b | 64 bits, or 128 for numbers of 64 and 128 |
| two-own | two lists, own steps | 7 * a + 11 * b + 1 | 3 * total + 5 * now | of the numbers |
| two-wide | two lists, own steps | 7 * a + 11 * b + 1, wide | a + b + a * b | as one-wide |
| product | two lists alone | a * b | plus | of the numbers |
| product-wide | two lists alone | a * b | plus | as one-wide |

- **The emulator has every byte of a GB10** (gate 2162), from the installed package after a move, Release with -O2 and Debug with -O0, main eacf249e. All are exact. No change of the emulator is needed.
- **With no number** the result is the number to start from, not changed. Its type is that of the result. The lists and the bytes around the result stay.
- **A product is worked out in the type of the lists** and only then added to a wider total, as C++ asks: 100000 * 100000 of `unsigned` adds 1410065408 to a total of 64 bits. 384 rows of product-wide, of u32 and u64, show it. (`check.py --controls` counts 576, as it takes in u128, whose total is no wider.)
- **The order:** CUDA goes from the first number to the last. C++ leaves it open, so the two "own" forms hold what CUDA 13.5 does, not what a program may count on.
- Products and sums that C++ does not define are not in, also not those of `uint16_t` past `int`.
- **Controls**, the same counts in Release and Debug: `-DFAULT_REDUCE` puts plus for the reduction, and misses in 25,581 rows of the five forms with own steps. `-DFAULT_CHANGE` leaves the change out, and of a pair takes the first: 23,811. `-DFAULT_INIT` starts from 0: 35,778, with all 1,120 empty rows. `check.py --controls` works out the three counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert` of the values, are all rejected: no change (13,637 rows), plus for the reduction of one list (15,344) and of two (10,237), a pair exchanged (10,185), the second list standing still (17,230), plus for the product (10,224), 0 for the start of the short form (10,560).
- Not here: floats, and iterators that are no pointers.


CTest: `libcudacxx_transform_reduce_replay` holds the answers to gb10.txt, `libcudacxx_transform_reduce_faults` builds the program with each of -DFAULT_CHANGE, -DFAULT_INIT, -DFAULT_REDUCE and requires that each misses them,
and `libcudacxx_transform_reduce_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
