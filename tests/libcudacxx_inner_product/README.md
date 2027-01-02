# `cuda::std::inner_product` in a kernel, both overloads (EMU-LCX-NUMERIC-INNER-PRODUCT-OVERLOAD-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has two overloads for kernels. **Missing until now:** main and the queue have no test of either.

Ten types of 8 to 128 bits, 0 to 32 pairs, 528 rows for each of four forms, 21,120 in all, 640 with no pair. The number to start from is never 0.

| Form | Call | Of a pair | Into the total | Type of the total |
|---|---|---|---|---|
| two-own | own steps | 7 * a + 11 * b + 1 | 3 * total + 5 * now | of the numbers |
| two-wide | own steps | 7 * a + 11 * b + 1, wide | total + now + total * now | 64 bits, or 128 for numbers of 64 and 128 |
| product | default | a * b | plus | of the numbers |
| product-wide | default | a * b | plus | as two-wide |

- **The emulator has every byte of a GB10** (gate 2173), from the installed package after a move, Release with -O2 and Debug with -O0, main eacf249e. All are exact. No change of the emulator is needed.
- **Reference used again:** the inputs are those of the two-list forms of `transform_reduce` (gate 2162), and the 40 digests of the two GB10 runs are the same.
- **With no pair** the result is the number to start from. Its type is that of the result. The lists and the bytes around the result stay.
- **The order** is from the first pair to the last. Here C++ asks for that, other than for `transform_reduce`.
- **A product is worked out in the type of the lists** and only then added to a wider total: 100000 * 100000 of `unsigned` adds 1410065408 to a total of 64 bits. 384 rows of u32 and u64 show it.
- Products and sums that C++ does not define are not in, also not those of `uint16_t` past `int`.
- **Controls**, the same counts in Release and Debug: `-DFAULT_REDUCE` puts plus for the own step into the total, and misses in 10,237 rows. `-DFAULT_CHANGE` takes the first number of a pair for the own step and for the product: 19,101. `-DFAULT_INIT` starts from 0: 21,029, with all 640 empty rows. `check.py --controls` works out the three counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert` of the values, are all rejected: a + b for the product (10,224 rows), a * a (10,184), the product in the type of the total (384), plus for the own step (10,237), a pair exchanged (10,185), total and pair exchanged (5,103).
- Not here: floats, and iterators that are no pointers.


CTest: `libcudacxx_inner_product_replay` holds the answers to gb10.txt, `libcudacxx_inner_product_faults` builds the program with each of -DFAULT_CHANGE, -DFAULT_INIT, -DFAULT_REDUCE and requires that each misses them,
and `libcudacxx_inner_product_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
