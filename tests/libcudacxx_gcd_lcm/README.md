# `cuda::std::gcd` and `lcm` in a kernel (EMU-LCX-CUDA-STD-NUMERIC-GCD-LCM-AUDIT, 30 December 2026)
All 100 pairs of the ten types of 8 to 128 bits, as the two arguments may have different types: 200 cases of 2,048 inputs. 47546 edge pairs; 151754 with a zero; 146227 with a negative. The edges are all pairs of small numbers, 0, and the smallest, the largest and their neighbours; the rest are random with a common factor. Only pairs whose exact answer fits the result's type are in, as the others are undefined.

- **The emulator has every answer of a GB10**, 409,600 of 409,600 (gate 1964), and all are exact: never negative, gcd(0, n) is |n|, gcd(0, 0) and lcm(0, n) are 0, also for the smallest number of a signed type. The gap is the missing test: nothing on main or in the queue calls these. No change of the emulator is needed.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Between them only `emu/runtime_core.cpp` changed, for the registration of memory.
- **Control `-DFAULT_SIGN`** keeps the sign of a negative argument: the 150 cases with a signed argument miss, the 50 without do not.
- Not here: answers that do not fit, and CUDA's own assertions. From its text, not from a run: the assertion of `lcm` asks `max / val1 > val2`, so with assertions on it would refuse a few answers that do fit, such as `lcm(INT_MAX, 1)`.


CTest: `libcudacxx_gcd_lcm_replay` holds the answers to gb10.txt, `libcudacxx_gcd_lcm_faults` builds the program with each of -DFAULT_SIGN and requires that each misses them,
and `libcudacxx_gcd_lcm_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
