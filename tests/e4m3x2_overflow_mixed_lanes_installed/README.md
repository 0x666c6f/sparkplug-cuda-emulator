# Packed E4M3 FP32 overflow successor beside the opposite-sign midpoint

The probe pairs the signed `464` midpoint with the immediately larger
FP32 magnitude of the opposite sign. Each pair runs in both lane orders
under both saturation settings. CUDA's fixed nearest-even rounding sends
the exact midpoint to the largest finite E4M3 value.

| Saturation | Positive midpoint, negative successor | Reversed | Positive successor, negative midpoint | Reversed |
| --- | --- | --- | --- | --- |
| None | ff7e | 7eff | fe7f | 7ffe |
| Finite | fe7e | 7efe | fe7e | 7efe |

Forcing finite saturation changes only the successor lane in each
unsaturated word, from the signed NaN encoding to the signed largest
finite encoding. The exact midpoint lane keeps its original encoding.

Compile `overflow.cu` as C++17 against CUDA 13.5.1 to regenerate the host
reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to
regenerate the hardware reference in `golden.hex`. The two outputs match.

A second control swaps the two lanes of `__nv_cvt_float2_to_fp8x2` in the
moved header. Because each pair also runs with its lanes reversed, the
expected result comes from the GB10 words themselves: every word with its
bytes exchanged, which is the word of the reversed pair (`ff7e` becomes
`7eff`, `fe7e` becomes `7efe`). All eight words must change exactly that
way, and the restored header must reproduce the golden words.
