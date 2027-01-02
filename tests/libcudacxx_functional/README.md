# `<cuda/std/functional>` in a kernel

`functional.cu` calls 23 function objects for each of 10 types: `int8_t` to `uint64_t`, `float` and `double`. They are `plus`, `minus`, `multiplies`, `divides`, `modulus`, `negate`, the six comparisons, `logical_and`, `logical_or`, `logical_not`, `bit_and`, `bit_or`, `bit_xor`, `bit_not`, the transparent `plus<>` through `invoke`, `not_fn`, `bind_front` and `reference_wrapper`. Each type has 1,024 pairs: edge values, and for floats signed zeros, subnormals, infinities and NaNs with payloads. The signed types of 32 and 64 bits leave out the pairs whose result C++ does not define.

- **GB10:** gate 2340, twice the same. The emulator has every bit of the GB10 for the whole-number types, and for all comparisons and logical operators.
- **Floats:** where an arithmetic operator gives a NaN, the GB10 gives its own words (`0x7FFFFFFF` for FP32; `0xFFF8000000000000` for an FP64 operation without an answer; `-` keeps an FP64 NaN as it is). The emulator gives those of the host's compiler. **These NaN words are UNSUPPORTED** (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01) until the emulator gives the GB10's exact words: the comparison collapses each such NaN to one word, as `tests/libcudacxx_cmath` does, and those results do not count as coverage. Every other bit is held.
- **Python:** every answer of the whole-number types, and every float comparison, is also held to what C++ says.
- **Controls:** `-DFAULT_BIND_ORDER` binds the second argument first; `-DFAULT_COPY` gives `reference_wrapper` a copy. Both miss.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a functional.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_functional_replay` holds the answers to gb10.txt, `libcudacxx_functional_faults` builds the program with each of -DFAULT_BIND_ORDER, -DFAULT_COPY and requires that each misses them,
and `libcudacxx_functional_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
