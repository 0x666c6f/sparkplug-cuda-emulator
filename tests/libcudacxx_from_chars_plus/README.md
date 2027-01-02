# `cuda::std::from_chars` of unsigned types refuses a sign, in a kernel (EMU-LCX-FROM-CHARS-UNSIGNED-PLUS-REFUSAL-AUDIT, 30 December 2026)
**Already proven** (gate 1982): "+" alone and "+" before digits in each base from 2 to 36, 5,250 rows for each type: `invalid_argument` and no byte consumed. There the number before the call is always 77, and the memory around it is not looked at.

**Added here:** those two. Twelve texts ("+", "+0", "+1", "+" before the largest number and before one more, "++1", "+-1", "-+1", "+ 1", "+" before a letter that is no digit, "-", "-1") in each base over four numbers (77, 0, the largest, a third of it), for u8 to u128: 8,400 answers. Digits stand behind the end of each text.

- **The emulator has every byte of a GB10** (gate 2054), as C++ asks: `invalid_argument`, nothing consumed, the number as it was, and 16 bytes before it and at least 16 behind it untouched. No change of the emulator is needed.
- **Controls:** `-DFAULT_PLUS` takes a plus in front, as `strtoul` does, and misses in the 6,300 rows that start with one. `-DFAULT_ZERO` leaves 0 after an error, and misses in the 6,300 where the number was not 0. `-DFAULT_WIDE` writes a byte behind the number, and misses in all.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Main 9ef9df30 was not tried here.


CTest: `libcudacxx_from_chars_plus_replay` holds the answers to gb10.txt, `libcudacxx_from_chars_plus_faults` builds the program with each of -DFAULT_PLUS, -DFAULT_WIDE, -DFAULT_ZERO and requires that each misses them,
and `libcudacxx_from_chars_plus_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
