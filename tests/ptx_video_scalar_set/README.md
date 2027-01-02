# Scalar vset

`check.py` replays scalar `vset.atype.btype.cmp` without a secondary operation, for u32/s32 a and b and every comparison
(eq, ne, lt, le, gt, ge), through `tools/inline_ptx.py` and `emu/ptx_video_scalar_set.h`. It covers 23 forms;
`vset.u32.u32.eq` is lowered with `tests/ptx_video_scalar_misc`. It compares the emulator with the words of two GB10
runs of the same source (`gb10.json`) and with an exact integer rule (`oracle.py`).

Rule (PTX ISA 9.5 Section 9.7.17.6): a and b are read by their types and compared exactly; d is 1 or 0. The rule gives
every word of all 23 forms.

Evidence: GB10 jobs 3731 and 3732 ran this exact source (sha256 in `gb10.json`) in two fresh processes, with
byte-identical output.

Inputs: 16,384 rows:

- rows below 8,192: every pair of 64 boundary words for a and b, including a equal to b;
- rows 8,192 to 10,239: b equal to a;
- rows 10,240 to 12,287: each byte of b one more, one less or equal to that of a;
- the other rows: random words.

Controls, all of which must be rejected:

- two wrong rules: a read unsigned, b read unsigned;
- six wrong sources, each a single changed form: three operand-signedness and three predicate controls.

`vset.s32.s32.eq.sat` and `vset.u16.s16.lt`, which ptxas rejects, must fail translation.
