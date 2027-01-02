# The random engines of CUDA 13.5's libcu++, and four of them in a kernel (EMU-LCX-RANDOM-ENGINE-COVERAGE-BASELINE, 31 December 2026)
## Inventory of `<cuda/std/random>` and `<cuda/random>`, CCCL 3.5.0
| Name | Test before | Now |
|---|---|---|
| `cuda::pcg64`, `pcg64_engine` | on main: `libcudacxx_pcg`, `libcudacxx_pcg_discard` | as it was |
| `cuda::std::minstd_rand0`, `minstd_rand` | none | here |
| `cuda::std::philox4x32`, `philox4x64` | none | here |
| `linear_congruential_engine` and `philox_engine` with other parameters | none | open |
| `seed_seq`, and an engine seeded with one | none | open |
| `generate_canonical` and the 17 distributions | none | open |
| `<<` and `>>` of an engine, host only | none | open |

CUDA 13.5 does **not** have the other engines of C++: `mt19937`, `ranlux24`, `ranlux48`, `knuth_b`, `default_random_engine`, `random_device`, nor the adaptors.

## What is held here
512 rows for each engine: a seed, a jump up to 2^64 - 1, and a counter. From each: the first 16 words; two after `seed` and `discard`; two after three words and `discard`; `==` and `!=`; for Philox six after `set_counter`; and once the ten thousandth word from the default seed.

- **The emulator has every byte of a GB10** (gate 2195), from the installed package after a move, Release with -O2 and Debug with -O0, main 1bca3352. No change of the emulator is needed.
- **Two references that are not CUDA's:** the engines in `check.py` are written from their definition, and give all 2,048 rows. The ten thousandth words are those that C++ prints for these engines: 1043618065, 399268537, 1955073260 and 3409172418970261260.
- **Control `-DFAULT_SEED`** adds one to the seed, and misses in 1,976 rows, in Release and Debug alike: all 1,024 of Philox, and 952 of 1,024 of minstd. The other 72 have a seed whose rest by 2147483647 is 0, which counts as 1, as the next one does. `check.py --controls` works it out.
- **Broken copies of CUDA's headers**, tried on the CPU without the `static_assert`, are all rejected: 9 rounds for 10 (512 rows), no carry in the counter after a long jump (120), `set_counter` in the other order (896), seed 0 left at 0 (72), the multiplier of `minstd_rand0` in `minstd_rand` (512).
- The words are of 64 bits: `uint_fast32_t`, the type of three of the engines, has 64 bits on Linux.


CTest: `libcudacxx_random_engines_replay` holds the answers to gb10.txt, `libcudacxx_random_engines_faults` builds the program with each of -DFAULT_SEED and requires that each misses them,
and `libcudacxx_random_engines_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
