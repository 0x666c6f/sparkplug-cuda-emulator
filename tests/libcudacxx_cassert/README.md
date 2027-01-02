# `<cuda/std/cassert>` in a kernel

`cassert.cu` follows the steps of Collatz from 2,048 odd numbers to 1, at most 1,000, with an `assert` on each step whose condition counts how often it is evaluated, and one on the count at the end.

- **assert holds:** every assert holds, and each condition is evaluated once, as NDEBUG is not defined.
- **GB10:** gate 2409, twice the same, every bit. **Python:** every word is also held to the steps.
- **Control:** the same source with `-DNDEBUG`: assert does not evaluate its condition, the count is 0, and the answers miss, on a GB10 (gate 2409) as here.
- **Not here: an assert that fails.** A GB10 prints `file:line: function: block: [3,0,0], thread: [232,0,0] Assertion \`r != 1000\` failed.` and the launch returns `cudaErrorAssert` (gates 2403, 2409). The emulator stops the program with the host's message of `assert` instead (EMU-LCX-DEVICE-ASSERT-ERROR-01).
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cassert.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cassert_replay` holds the answers to gb10.txt, `libcudacxx_cassert_faults` builds the program with each of -DNDEBUG and requires that each misses them,
and `libcudacxx_cassert_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
