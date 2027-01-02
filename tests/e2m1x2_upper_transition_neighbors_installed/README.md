# Packed E2M1 opposite-sign neighbors of the final finite tie

The inputs are the positive FP32 predecessor of 5.0 (`0x409fffff`) and
the negative FP32 value immediately above 5.0 in magnitude (`0xc0a00001`).
The probe runs both lane orders under every public rounding mode.

| Rounding | Positive neighbor first | Negative neighbor first |
| --- | --- | --- |
| Nearest-even | f6 | 6f |
| Toward zero | e6 | 6e |
| Upward | e7 | 7e |
| Downward | f6 | 6f |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Substituting
toward-zero for nearest-even changes only the nearest-even result in
both lane orders. Exactly one nibble changes in each byte of that pair.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.

A second control swaps the two lanes of `__nv_cvt_float2_to_fp4x2` in the
moved `cuda_fp4.h`. Because each pair also runs with its lanes reversed, the
expected result comes from the GB10 bytes themselves: every byte with its
nibbles exchanged, which is the byte of the reversed pair (`f6` becomes `6f`,
`e7` becomes `7e`). All eight bytes must change exactly that way, and the
restored header must reproduce the golden bytes.
