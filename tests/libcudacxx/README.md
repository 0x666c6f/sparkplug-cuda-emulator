# libcu++ in a kernel: 65 cases with the answers of a GB10

`cases.h` has 65 cases over libcu++ as kernels use it: bits, bitset, limits, array, span, mdspan and submdspan, tuple, pair, optional, expected, variant, inplace_vector, string_view, cstring, charconv, chrono and calendar, ratio, complex, the exact functions of cmath, numeric, the `cuda::` integer functions, random numbers, atomics and more. Each case makes one 64-bit number from four random ones, for 65,536 inputs; `mix` lets each bit of each part count.

- **Same source:** `cases.cu` launches every case with `cuda::launch`, and is the program of both nvcc and the emulator (by the steps of docs/CCCL.md). `device.cu` is the first GB10 program, which made golden.txt.
- **GB10:** golden.txt holds a SHA-256 of the answers of each case. `nvcc -fmad=false` gives these digests with both device.cu and cases.cu (gate 2596, twice the same), and so does the emulator. Case `cstring_` hashes its bytes as `unsigned char`: a plain `char` is signed on x86-64 and unsigned on aarch64, and nvcc takes the host's. With that source, cases.cu and device.cu give golden.txt again (gate 3013, twice the same), and so does the emulator with `-fsigned-char` as on x86-64.
- **Not here, and not coverage:** with nvcc's default `-fmad=true`, case `complex_` differs, because nvcc fuses a product and a sum in libcu++'s complex code (docs/CCCL.md). The functions of `<cuda/std/cmath>` that a GPU approximates are in tests/libcudacxx_cmath_float, not here. `cuda::add_overflow<int>(u, i)` with an unsigned `u` and a negative `i` is not in the cases: where the sum does not fit, a GB10 says it fits for 4,317 of 65,536 inputs (for example 0xA9320579 + (-0x0AC54493)).
- **Control:** `-DFAULT_NEXT` answers each input with the next one, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -fmad=false -arch=sm_121a cases.cu`, `./a.out IN OUT`, `python3 -IB check.py --freeze OUT` gives golden.txt.

CTest: `libcudacxx_cases_replay` holds the answers to golden.txt, `libcudacxx_cases_faults` builds the program with -DFAULT_NEXT and requires that it misses them,
and `libcudacxx_cases_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
