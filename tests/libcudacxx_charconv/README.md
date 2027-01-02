# `cuda::std::to_chars` and `from_chars` of whole numbers in a kernel (EMU-LCX-CUDA-STD-CHARCONV-DEVICE-INTEGER-AUDIT, 30 December 2026)
Ten types of 8 to 128 bits and `char`, each base from 2 to 36, 2,560 inputs for each function and type. An answer is the end pointer, the error code, the number, and the whole buffer of 152 bytes with the bytes around the range.

- **The emulator has every byte of a GB10** in all 56,320 answers (gate 1971). The gap is the missing test: nothing on main or in the queue calls these. No change of the emulator is needed.
- **to_chars:** 0, the smallest and the largest numbers, powers of the base and their neighbours; ranges that fit exactly, are larger, one or two short, of 1 and of 0 bytes. Where it does not fit: `value_too_large`, the end of the range as the pointer, and no byte written, but for a minus sign if there was room for one.
- **from_chars:** limits and one past them, both cases of letters, leading zeros, signs, digits of the next base, other bytes up to 0xff, empty and cut ranges with more digits behind the end. After an error the number is as it was.
- **CUDA's own `from_chars` misses an overflow**, on the GB10 too: "354" to a `uint8_t` is 98 with no error, where C++ asks for `result_out_of_range`. It looks only for a new number smaller than the last one, and a number that wraps can be larger. 212 of the 28,160 answers, in all ten types, up to 128 bits. The emulator gives CUDA's answers and `gb10.txt` is the reference, not C++. `check.py FILE -v` has an example of each type.
- **The sign of `char`** is the host's: unsigned on AArch64 and on the GB10, signed on x86-64, where a `"-1"` parses to -1 instead of giving `invalid_argument`. So two more cases run `signed char` on the inputs of `char` (gate 2432, which gives the first 22 cases the same bytes as gate 1971). Where `char` is unsigned, its answers are held to the GB10's answers for `char`; where it is signed, byte for byte to the GB10's answers for `signed char`.
- **Control `-DFAULT_TOUCH`** writes a zero behind the text, as `itoa` does, and sets the number after an error, as `strtol` does: all 24 cases miss.
- Not here: floats, which CUDA refuses to compile, and `char` past 127, whose value depends on the sign of `char`.
- Built with the headers of main 95873d38 and the library of 4f9050ed. Between them only `emu/runtime_core.cpp` changed, for the registration of memory.


CTest: `libcudacxx_charconv_replay` holds the answers to gb10.txt, `libcudacxx_charconv_faults` builds the program with each of -DFAULT_TOUCH and requires that each misses them,
and `libcudacxx_charconv_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
