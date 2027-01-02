# `thrust::ranlux48`, with Thrust's own seeding

`ranlux48.cu` default-constructs `thrust::ranlux48` (`discard_block_engine<ranlux48_base, 389, 11>`) and `thrust::ranlux48_base` (`subtract_with_carry_engine<uint64_t, 48, 5, 12>`), seed 19780503. It records 26 words of 64 bits:
- the first 24 words of `ranlux48`, which cross the first block boundary after word 11: word 12 is base word 390;
- word 10000 of `ranlux48_base`, **192113843633948**;
- word 10000 of `ranlux48`, **88229545517833**.

The two word-10000 values are the ones Thrust's headers state.

**Thrust's seeding is not the standard library's.** Thrust fills each 48-bit element of the state from one word of its linear congruential engine. libstdc++'s `std::ranlux48_base` uses two words per element, as C++ has it. So every word here differs from the standard library's, which gives 61839128582725 and 249142670248501 as its words 10000. check.py computes the standard library's 26 words too, and refuses an output equal to them. `tests/thrust_random_discard_block` (ranlux24, 24-bit words) is not affected: one word per element is the same either way there.

- **Reference, host only:**
  - the same source built by nvcc 13.5 (V13.5.79, CCCL 3.5.0) for the host, identical in C++17 and C++20; `nvcc135.txt` holds the SHA-256 of its words;
  - no GB10 result is claimed.
- **Python:** every word is computed from C++'s definitions of the two engines, with Thrust's one-word seeding, not from Thrust's header.
- **Control `-DFAULT_USED_BLOCK`** uses 10 of each block of 389, not 11. 15 words miss: words 11 to 24 and word 10000 of `ranlux48`. Word 10000 of `ranlux48_base` is unchanged.
- The program refuses an IN from `check.py --inputs` with another name. For nvcc: `nvcc -std=c++17 -x cu ranlux48.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --reference`.

CTest: `thrust_random_ranlux48_replay` holds the words to nvcc135.txt and to the definitions, `thrust_random_ranlux48_faults` builds the program with -DFAULT_USED_BLOCK and requires that it misses them, and `thrust_random_ranlux48_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md, and need CCCL (`CUDA_EMULATOR_LIBCUDACXX`, or `CUDA_EMULATOR_FIXTURES=ON`).
