# `cuda::std::from_chars` at the largest number of an unsigned type, in a kernel (EMU-LCX-FROM-CHARS-BASE-ENDPOINT-UNSIGNED-AUDIT, 30 December 2026)
**Already proven at bases 2 and 36** for u8, u16, u32, u64 and u128: a number that is too large and ends at another byte, with the bytes consumed and the number before the call (gate 1995). Not staged again.

**Missing until now:** the largest number that fits, followed by another byte, in any base; the largest number at all for u8 and u16 in base 2 and u64 in base 36; and the memory around the number. This has them: the largest number, the one below and the one above, in each base from 2 to 36, with and without zeros in front, before 14 other bytes and at the end of the range. 15,750 answers, 900 of them at bases 2 and 36.

- **The emulator has every byte of a GB10** (gate 2035), and all are as C++ asks. No change of the emulator is needed. CUDA finds each overflow here, as one past the largest wraps to 0.
- **Consumed:** all digits and no other byte. **After `result_out_of_range`** the number is as it was.
- **Around the number:** 16 bytes before it and at least 16 behind it stay.
- **Controls:** `-DFAULT_NEXT` takes the byte that is no digit, and misses in all 14,700 rows that have one. `-DFAULT_LIMIT` leaves the limit after an error, and misses in the 4,200 of 5,250 where the number before was another. `-DFAULT_WIDE` writes a byte behind the number, and misses in all.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Main 9ef9df30 was not tried here.


CTest: `libcudacxx_from_chars_largest_replay` holds the answers to gb10.txt, `libcudacxx_from_chars_largest_faults` builds the program with each of -DFAULT_LIMIT, -DFAULT_NEXT, -DFAULT_WIDE and requires that each misses them,
and `libcudacxx_from_chars_largest_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
