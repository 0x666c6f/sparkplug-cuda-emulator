# `cuda::std::iota` in a kernel (EMU-LCX-NUMERIC-IOTA-BOUNDARY-AUDIT, 31 December 2026)
**Supported:** `<cuda/std/numeric>` of CUDA 13.5 (CCCL 3.5.0) has it for kernels, with one overload. **Missing until now:** main and the queue have no test of it; `iota` in `cuda_tile.h` is another function.

36 pairs of a list and a start, 0 to 32 numbers, 528 rows each, 19,008 in all, 576 of them empty. Ten integer types of 8 to 128 bits, each with a start of its own type, of a wider and of a narrower one; `float`, `double`, `float` from `int`, `int` from `float`, `double` from `float`; and pointers.

- **The emulator has every byte of a GB10** (gate 2185), from the installed package after a move, Release with -O2 and Debug with -O0, main eacf249e. All are exact. No change of the emulator is needed.
- **Empty:** nothing is written. The 64 bytes before the list and at least 64 behind it stay in all rows.
- **It counts in the type of the start**, not of the list: a `uint32_t` list from `uint16_t` 65535 goes on with 0. 2,615 rows wrap. A list of a wider type from a `float` of 16777216 stays there, as 16777216 + 1 is no `float`; 543 rows of floats stand still.
- Where the number behind the last would not fit a signed start of 32 bits or more, C++ does not define it: not in.
- **Controls**, the same counts in Release and Debug: `-DFAULT_STEP` counts by two, and misses in 17,389 rows. `-DFAULT_FIRST` begins one too late: 17,708. `check.py --controls` works out both counts.
- **Broken copies of CUDA's header**, tried on the CPU without the `static_assert` of the values, are all rejected: two steps for one (17,269 rows), a write into an empty list (576), a write behind the last (19,004), counting in the type of the list (896).

## nvcc does not wrap `++` of a signed 8- or 16-bit number
An `int16_t` or `int32_t` list from `int8_t` 126 is 126, 127, -128, ... by C++: the sum is an `int`, and gcc and nvcc convert it back by wrapping. nvcc 13.5 with its optimizer gives **126, 127, 128, 129** on the GB10, for `iota` and for a plain loop with `++s`; so too from `int16_t` 32766. With `-Xcicc -O0` it gives -128, as `s = V(s + 1)` does at every level. Unsigned starts wrap at every level.
So this is not of the hardware, but of the optimizer of nvcc, and the emulator keeps the answer of C++. A first capture with such rows (gate 2182) differed in just these 134 of 19,008. They are not in `gb10.txt`, as their answer depends on -O; `nvcc_increment.cu` and `nvcc_increment.txt` (gate 2183) show them.

## Use
Not here: NaN as a start, `__half`, and iterators that are no pointers.

CTest: `libcudacxx_iota_replay` holds the answers to gb10.txt, `libcudacxx_iota_faults` builds the program with each of -DFAULT_FIRST, -DFAULT_STEP and requires that each misses them,
and `libcudacxx_iota_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
