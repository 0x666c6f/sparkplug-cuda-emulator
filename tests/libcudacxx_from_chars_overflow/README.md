# `cuda::std::from_chars` where the number does not fit, in a kernel (EMU-LCX-CUDA-STD-CHARCONV-FROM-CHARS-OVERFLOW-AUDIT, 30 December 2026)
The broad test (gate 1971) and that of the prefixes (gate 1982) already have numbers that are too large, with more digits and up to the end of the range. They have none past 16 bits with another byte behind the digits, and the number before the call is always 77. This has those two: 2,560 rows for each of ten types of 8 to 128 bits, bases 2 to 36, no number fits.

- **The emulator has every answer of a GB10**, 25,600 of 25,600 (gate 1995). No change of the emulator is needed.
- **Consumed:** all digits, also those behind the one that is too many, up to the first byte that is no digit of the base (13 bytes, the first digit past the base, or the end of the range with digits behind it).
- **The number before the call stays** with `result_out_of_range`: 77, 0, -1, the limits and their neighbours, a third of the largest.
- **CUDA misses the overflow in 2,590 of these 25,600**, the defect of its header found with gate 1971, on the GB10 too: ec is 0 and the number is overwritten with one that wrapped. The bytes consumed are right there as well. These rows are chosen near the limits, so this is no rate for other numbers. `gb10.txt` is the reference.
- **Control `-DFAULT_STOP`** stops at the digit that is too many. **Control `-DFAULT_LIMIT`** leaves the limit of the type, as `strtol` does. Each misses in all ten types.
- Built with the headers of main 95873d38 and the library of 4f9050ed; between them only `emu/runtime_core.cpp` changed, for the registration of memory.


CTest: `libcudacxx_from_chars_overflow_replay` holds the answers to gb10.txt, `libcudacxx_from_chars_overflow_faults` builds the program with each of -DFAULT_LIMIT, -DFAULT_STOP and requires that each misses them,
and `libcudacxx_from_chars_overflow_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
