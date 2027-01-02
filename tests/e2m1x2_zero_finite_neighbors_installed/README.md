# Packed E2M1 signed zero beside first-tie neighbors

Pair negative zero with each immediate positive FP32 neighbor of 0.25
and positive zero with each immediate negative neighbor of -0.25.
The finite input has the opposite sign from the zero input. The probe
runs zero-first and finite-first for each pair and each rounding mode.

| Rounding | Negative zero pairs | Positive zero pairs |
| --- | --- | --- |
| Nearest-even | 08 80 18 81 | 80 08 90 09 |
| Toward zero | 08 80 08 80 | 80 08 80 08 |
| Upward | 18 81 18 81 | 80 08 80 08 |
| Downward | 08 80 08 80 | 90 09 90 09 |

CUDA 13.5.1 host and GB10 agree on every byte. Substituting positive zero
for negative zero must clear only the sign bit of that input's nibble.
The finite lane and the original positive-zero pairs are checked against
their original bytes.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.

A second control swaps the two lanes of `__nv_cvt_float2_to_fp4x2` in the
moved `cuda_fp4.h`. Because each pair also runs with its lanes reversed, the
expected result comes from the GB10 bytes themselves: every byte with its
nibbles exchanged, which is the byte of the reversed pair (`08` becomes `80`,
`18` becomes `81`). All thirty-two bytes must change exactly that way, and the
restored header must reproduce the golden bytes.
