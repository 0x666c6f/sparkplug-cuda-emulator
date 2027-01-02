# Written prefixes in `cuda::std::from_chars`, in a kernel (EMU-LCX-CUDA-STD-CHARCONV-EXPLICIT-PREFIX-AUDIT, 30 December 2026)
The broad test of charconv (gate 1971) has no `0x` in base 16, no `0b` in base 2 and no `0o` in base 8. This has them: 26,145 rows of a sign, a prefix and a number in each base from 2 to 36, for ten types of 8 to 128 bits and `char`. An answer is the number, the bytes consumed and the error code. Digits stand behind the end of each text and must be left alone.

- **The emulator has every answer of a GB10**, 287,595 of 287,595 (gate 1982). No change of the emulator is needed.
- **No prefix is known, as C++ asks:** "0x1f" in base 16 is 0 with one byte consumed and no error. Letters that are digits of the base count: "0b1" in base 16 is 177.
- **Without a number** (empty, "-", "--1", "+1f", " 1", "x1"): `invalid_argument`, nothing consumed, and the number is as it was. A lone "-" is not consumed either.
- 885 answers have an overflow that CUDA misses, the defect of its header found with gate 1971. `check.py` counts them apart; `gb10.txt` is the reference.
- **The sign of `char`** is the host's: unsigned on AArch64 and on the GB10, signed on x86-64, where "-1" parses to -1. Where `char` is unsigned, its answers are held to those of the GB10 for `char`; where it is signed, byte for byte to those of the GB10 for `int8_t`, which has the same inputs.
- **Control `-DFAULT_PREFIX`** takes a prefix that fits the base, as `strtol` does. **Control `-DFAULT_INVALID`** gives 0 and goes past the sign where there is no number. Each misses in all 11 types.
- Built with the headers of main 95873d38 and the library of 4f9050ed; between them only `emu/runtime_core.cpp` changed, for the registration of memory.


CTest: `libcudacxx_from_chars_prefix_replay` holds the answers to gb10.txt, `libcudacxx_from_chars_prefix_faults` builds the program with each of -DFAULT_INVALID, -DFAULT_PREFIX and requires that each misses them,
and `libcudacxx_from_chars_prefix_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
