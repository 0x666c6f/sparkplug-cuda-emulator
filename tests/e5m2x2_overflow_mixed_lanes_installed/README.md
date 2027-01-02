# Packed E5M2 FP32 overflow midpoint beside its predecessor

The four pairs combine one signed `61440` overflow midpoint and the
opposite sign of its immediate FP32 predecessor in magnitude. Both
choices of the midpoint sign run in both lane orders. Conversion uses
CUDA's fixed nearest-even rounding.

| Saturation | Positive predecessor, negative midpoint | Reversed | Positive midpoint, negative predecessor | Reversed |
| --- | --- | --- | --- | --- |
| None | fc7b | 7bfc | fb7c | 7cfb |
| Finite | fb7b | 7bfb | fb7b | 7bfb |

The relocated test compares all eight words against `golden.hex`.
Forcing finite saturation replaces only the infinity in each of the
four unsaturated words. The finite neighbor and the explicitly
saturated words keep their original encodings.

Compile `overflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 for the
hardware reference. Both outputs matched.

A second control swaps the two lanes of `__nv_cvt_float2_to_fp8x2` in the
moved header. Because each pair also runs with its lanes reversed, the
expected result comes from the GB10 words themselves: every word with its
bytes exchanged, which is the word of the reversed pair (`fc7b` becomes
`7bfc`, `fb7b` becomes `7bfb`). All eight words must change exactly that
way, and the restored header must reproduce the golden words.
