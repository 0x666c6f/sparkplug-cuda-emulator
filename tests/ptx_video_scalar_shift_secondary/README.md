# Scalar vshl and vshr with a secondary operation

`check.py` replays `vshl` and `vshr` `.dtype.atype.u32` with `.clamp` or `.wrap`, with and without `.sat`, and a secondary
operation (`.add`, `.min`, `.max`), through `tools/inline_ptx.py` and `emu/ptx_video_shift_secondary.h`. It compares the
emulator with the words of two GB10 runs of the same source (`gb10.json`) and with an exact integer rule (`oracle.py`).

Lowered rule (PTX ISA 9.5 Section 9.7.17): a is read by its type; the u32 count is clamped to 32 (`.clamp`) or taken
modulo 32 (`.wrap`); the shift is exact, and `vshr` of a signed a is arithmetic; `.sat` clamps the shifted value to the
destination type; c is read by the destination type; the secondary operation adds c or takes the smaller or the larger
exactly; the low 32 bits are kept.

Evidence:

- GB10 jobs 3411 and 3412: all 96 ptxas-valid spellings (`generate.py --all`), two fresh processes, byte-identical. The
  rule gives every word of 58 forms and fails on each of the other 38.
- GB10 jobs 3417 and 3418: the 58-form source generated here, two fresh processes, byte-identical, the same words as
  the 96-form run for those forms.

The 38 forms in `refused.json` stay refused: no single rule of the form tried (shift width, `.sat` before or after the
secondary operation, how c is read, how the comparison reads the shifted value) gives their GB10 words. They are the 24
`vshl` forms with `.sat`, `vshl.u32.s32.u32` with `.min` or `.max` (4), `vshl.s32.u32.u32.clamp` with `.min` or `.max`
(2), `vshr.u32.s32.u32` without `.sat` with `.min` or `.max` (4), and `vshr.u32.u32.u32` with `.sat` and `.min` or `.max`
(4).

Inputs: 16,384 rows of (a, b, c). Rows below 8,192 pair 64 boundary words for a with 64 shift counts for b (0 to 39,
counts at 32-bit and 64-bit boundaries and counts with high bits set); c comes from the boundary list in rows below 4,096
and is random in rows 4,096 to 8,191. Rows 8,192 to 12,287 have random a and c with counts below 64; the other rows are
random words.

Controls: three wrong rules (32-bit shift, `.sat` after the secondary operation, c always signed) and ten wrong sources,
each a single changed form, all must be rejected: two `.sat` controls, two count-mode controls, four secondary-operation
controls, a shift-direction control and a source-signedness control. Each refused form is checked on its own statement,
and `vshl.s32.s32.s32.clamp.add` (an s32 count, which ptxas rejects) must fail translation.
