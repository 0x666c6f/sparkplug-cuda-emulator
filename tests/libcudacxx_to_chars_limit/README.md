# `cuda::std::to_chars` at the limit of its range

`limit.cu` calls `cuda::std::to_chars` for whole numbers in a kernel, from the libcu++ of a CUDA toolkit. It has the smallest and the largest number of each length, in each base from 2 to 36 and with each sign, for ten types of 8 to 128 bits and `char`: there a wrong count of the digits would show. Each is written into a range of just its size, and into one a byte less. That makes 31,906 answers.

`gb10.txt` has the SHA-256 of what a GB10 gave for each type, with CUDA 13.5. An answer is the offset of `ptr`, `ec`, and 152 bytes: 8 before the range, the range, and those behind it.

| Range | `ec` | `ptr` | Written |
|---|---|---|---|
| just fits | 0 | its end | the text |
| a byte short | `value_too_large` | its end | nothing, or the minus sign if there is a byte for it |

The bytes around the range stay in both.

| Test | What it does |
|---|---|
| `libcudacxx_to_chars_limit_replay` | every byte is that of the GB10, and exact |
| `libcudacxx_to_chars_limit_faults` | `FAULT_PAST` writes a byte past the end, and misses in the 15,953 short ranges alone. `FAULT_EXACT` refuses a range that just fits, and misses in all 15,953 of those |
| `libcudacxx_to_chars_limit_installed` | the replay from the installed package, after a move |

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl`, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in [tests/cccl_headers](../cccl_headers) as hosted CI does. Without either, CMake lists them as not registered. Each prints the version of CCCL that it ran with.

For a GB10: `python3 -IB check.py inputs in`, `nvcc -O3 -std=c++17 -arch=sm_121a limit.cu -o limit`, `./limit in out`, `python3 -IB check.py answers out`. Numbers past 127 in a `char` are not here, as its sign is the host's choice.
