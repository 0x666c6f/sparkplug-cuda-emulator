# Scalar vshl and vshr

`check.py` replays `vshl` and `vshr` `.dtype.atype.u32` with `.clamp` or `.wrap`, with and without `.sat`, without a
secondary operation, through `tools/inline_ptx.py` and `emu/ptx_video_scalar_shift.h`. The two plain
`.u32.u32.u32.clamp` forms are lowered with `tests/ptx_video_scalar_misc` and are not repeated here. It compares the
emulator with the words of two GB10 runs of the same source (`gb10.json`) and with an exact integer rule (`oracle.py`).

Lowered rule (PTX ISA 9.5 Section 9.7.17): a is read by its type; the count is clamped to 32 (`.clamp`) or taken
modulo 32 (`.wrap`); the shift is exact, and `vshr` of a signed a is arithmetic; `.sat` clamps to the destination type;
otherwise the low 32 bits are kept.

Evidence:

- GB10 jobs 3688 and 3689, all 30 forms (`generate.py --all`): two fresh processes, byte-identical. The rule gives
  every word of 22 forms.
- GB10 jobs 3690 and 3691, the exact 22-form test source: byte-identical, the same words. The emulator reproduces the
  digest.

The 8 `vshl` forms with `.sat` in `refused.json` stay refused: a GB10 does not saturate them as the rule says. The forms
with a secondary operation (`tests/ptx_video_scalar_shift_secondary`) refuse every `vshl` form with `.sat` for the
same reason.

Inputs: 16,384 rows. Rows below 8,192 pair 64 boundary words for a with 64 shift counts for b: 0 to 39, counts at 32-bit
and 64-bit boundaries, and counts with high bits set. Rows 8,192 to 12,287 have random a with counts below 64; the other
rows are random words.

Controls, all of which must be rejected:

- three wrong rules: `.sat` ignored, a read unsigned, `.clamp` and `.wrap` swapped;
- eight wrong sources, each a single changed form: two `.sat`, two count-mode, two source-signedness and two
  shift-direction controls.

Each refused form is refused on its own statement and under `--strict`. `vshl.s32.s32.s32.wrap`, an s32 count that
ptxas rejects, must fail translation.
