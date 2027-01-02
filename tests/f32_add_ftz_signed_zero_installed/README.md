# GB10 FP32 addition with subnormal and signed-zero operands, with and without FTZ

`f32_add_ftz_job2113_installed` has operands that straddle the smallest normal. This fixture adds the cases it does not have:
both operands subnormal, operands that are ±0, and an exact cancellation of ±2^-126. The seven pairs and their `add.rn.f32`
and `add.rn.ftz.f32` words are GB10 answers taken from the nominal panel of `tests/ptx_arithmetic`. Its 262,144 rows include each pair
64 or 128 times in the scalar lane, and its `arithmetic.in` and `arithmetic.out` match the SHA-256 digests of the GB10 capture in
`tests/ptx_arithmetic/gb10.json` (GB10 sm_121a, CUDA 13.5). Every row with the same pair gave the same two words. The
table stores the operands, plain and FTZ words, and three control words per row.

| Control | Rows that change | |
|---|---:|---|
| operand flush omitted (the plain result flushed) | 2 | `807fffff + 80000001` and `007fffff + 00000001` sum to ±2^-126 |
| result flush omitted (flushed operands, plain add) | 0 | once the operands are flushed, nothing subnormal is left |
| sign of a zero discarded | 4 | the four -0 answers |

The result-flush control is covered by `f32_add_ftz_job2113_installed`. The installed replay uses the repository translator
and the relocated package's headers and simulator archive.
