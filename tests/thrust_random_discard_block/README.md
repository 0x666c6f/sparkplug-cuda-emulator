# `thrust::random::discard_block_engine` across block boundaries, as `thrust::ranlux24`

`discard_block.cu` takes 48 words of a default-constructed `thrust::ranlux24` (seed 19780503). That type is `discard_block_engine<ranlux24_base, 223, 23>`: of each block of 223 words of `ranlux24_base`, the first 23 are used. The program then takes one word of the underlying engine through `base()`. It records 49 words of 64 bits:
- words 1 to 23 are words 1 to 23 of `ranlux24_base`;
- words 24 to 46 are its words 224 to 246, after the first boundary has discarded 200;
- words 47 and 48 are its words 447 and 448;
- the last is the next word of the underlying engine, word 449, **7778508**. check.py requires exactly that.

`libcudacxx_random_engines` and the other random fixtures hold `cuda::std` engines only. CUDA 13.5's `<cuda/std/random>` has no adaptors, and no other test has a Thrust engine.

- **Reference, host only:**
  - the same source built by nvcc 13.5 (V13.5.79, CCCL 3.5.0) for the host, identical in C++17 and C++20; `nvcc135.txt` holds the SHA-256 of its words;
  - libstdc++ 13.3's `std::discard_block_engine<std::ranlux24_base, 223, 23>` gives the same 49 words;
  - no GB10 result is claimed.
- **Python:** every word is computed from C++'s definitions, not from Thrust's header: [rand.adapt.disc] over the subtract-with-carry engine of [rand.eng.sub]. check.py also asserts the 10000th word of ranlux24, 9901578, which C++ states.
- **Control `-DFAULT_USED_BLOCK`** uses 22 of each block of 223, not 23. 26 of the 48 words miss, and the next word of the underlying engine becomes 11637358. libstdc++ with 22 gives the same.
- The program refuses an IN from `check.py --inputs` with another name. For nvcc: `nvcc -std=c++17 -x cu discard_block.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --reference`.

CTest: `thrust_random_discard_block_replay` holds the words to nvcc135.txt, to the definitions and to the next base word, `thrust_random_discard_block_faults` builds the program with -DFAULT_USED_BLOCK and requires that it misses them, and `thrust_random_discard_block_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md, and need CCCL (`CUDA_EMULATOR_LIBCUDACXX`, or `CUDA_EMULATOR_FIXTURES=ON`).
