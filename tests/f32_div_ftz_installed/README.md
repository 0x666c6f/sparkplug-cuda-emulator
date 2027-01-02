# GB10 FP32 division with FTZ: subnormal and zero operands and an underflowing quotient

Installed replay of `div.rn.f32` and `div.rn.ftz.f32` through the inline PTX translator on a relocated package.
`f32_div_layout_job2045_installed` covers `div.rn.f32` alone, built with `--ftz=false`.

`inputs.tsv` has nine rows: a label, the operands, `div.rn.f32` and `div.rn.ftz.f32`.

- `panel` (7 rows): both words are GB10 answers from the nominal panel of `tests/ptx_arithmetic`, whose `arithmetic.in` and
  `arithmetic.out` match the SHA-256 digests of `tests/ptx_arithmetic/gb10.json` (GB10 sm_121a, CUDA 13.5). The rows are a
  subnormal numerator (the quotient flushed to ±0), a subnormal denominator (±inf), a normal quotient below 2^-126 (±0) and -0
  divided by a normal number.
- `gap` (2 rows): `0x00ffffff / 2` in both signs. The exact quotient is 8,388,607.5 × 2^-149, a tie that rounds to even up to
  2^-126. The `div.rn.ftz.f32` word (±0) is the GB10's, from rows 16,777,214 and 16,777,215 of the FTZ sweep `gap.out` in the
  same file of digests. The sweep stores FTZ results alone, so the `div.rn.f32` word of these two rows is the exact
  quotient rounded to nearest-even, not a GB10 answer.

Controls, counted against the GB10 `div.rn.ftz.f32` word:

| Control | Rows changed |
|---|---:|
| operand flush omitted (plain quotient, flushed) | 6 |
| result flush omitted (flushed operands, plain quotient) | 4 |
| flush decided after the rounding | 2 (only the tie rows) |
| sign of a zero discarded | 4 |
