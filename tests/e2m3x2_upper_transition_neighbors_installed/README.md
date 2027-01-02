# Packed E2M3 neighbors of the last finite halfway point

The last finite E2M3 rounding midpoint is 7.25, between 7.0 and 7.5.
The probe pairs the positive predecessor (`0x40e7ffff`) with the negative
value immediately above 7.25 in magnitude (`0xc0e80001`). It also pairs
the positive successor (`0x40e80001`) with the negative value immediately
below 7.25 in magnitude (`0xc0e7ffff`). Each pair runs in both lane orders
under all four public rounding modes.

CUDA 13.5.1 host and GB10 agree on the golden words. Each mode emits four
words in source order. Substituting toward-zero for nearest-even changes
each of the four nearest-even words to its toward-zero counterpart.
The other twelve words retain their original bytes.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.

A second control swaps the two lanes of `__nv_cvt_float2_to_fp6x2` in the
moved `cuda_fp6.h`. Because each pair also runs with its lanes reversed, the
expected result comes from the GB10 words themselves: every word with its
bytes exchanged, which is the word of the reversed pair (`3f1e` becomes
`1e3f`, `3e1f` becomes `1f3e`). All sixteen words must change exactly that
way, and the restored header must reproduce the golden words.
