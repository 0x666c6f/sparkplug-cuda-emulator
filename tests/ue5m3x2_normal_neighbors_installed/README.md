# Packed UE5M3 FP32 neighbors of the normal-transition midpoint

UE5M3 has no sign bit: CUDA discards the input sign, then rounds the
magnitude. The largest subnormal is `7 * 2^-17` (code `0x07`) and the smallest
normal is `2^-14` (code `0x08`), so the normal-transition midpoint is
`15 * 2^-18`. The fixture converts the FP32 values immediately below and above
it in magnitude with `__nv_cvt_float2_to_ue5m3x2`. It pairs a positive
below-midpoint neighbor with a negative above-midpoint neighbor, then a
positive above-midpoint neighbor with a negative below-midpoint neighbor. Each
pair runs in both lane orders, under all four `cudaRoundMode` values and both
saturation settings: 32 packed words.

CUDA 13.5.1 host and GB10 agree for both saturation settings: nearest-even
returns `0x0807`, `0x0708`, `0x0708`, `0x0807`; toward zero and toward
negative infinity return `0x0707`; toward positive infinity returns `0x0808`.
Both input signs give the same code. The installed test compares all 32 words
against `golden.hex`.

A deliberate fault makes the FP32 narrowing use toward-zero in place of
nearest-even. It must change exactly the above-midpoint lanes of the
nearest-even words to `0x07` and leave every other word unchanged.

Build `neighbors.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run
on GB10 to regenerate the reference. The same source builds as C++17 against
the CUDA toolkit headers to regenerate the host comparison.
