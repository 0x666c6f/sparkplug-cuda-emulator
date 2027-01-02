# SIMD video instructions with .add

`check.py` replays `vadd2`, `vsub2`, `vavrg2`, `vabsdiff2`, `vmin2`, `vmax2` and their four-lane forms with `.add`,
every u32/s32 type triple, 96 forms with the default lane selectors and mask, through `tools/inline_ptx.py` and
`emu/ptx_video_simd_accumulate.h`. It compares the emulator with the words of two GB10 runs of the same source
(`gb10.json`) and with an exact integer rule (`oracle.py`).

Rule (PTX ISA 9.5 Section 9.7.17.7): each 16-bit or 8-bit lane of a and b is read by the type of its operand; the lane
results are exact; d is c plus the sum of the lane results, in 32 bits. The destination type does not change d.
`vavrg` halves the exact sum and rounds a tie away from zero. That is what a GB10 gives for every lane, and what
`tests/ptx_video_simd_minmax` found for the forms without `.add`. Rounding a tie up instead fails on the 12 `vavrg` forms
that have a signed operand.

Evidence: GB10 jobs 3573 and 3574 ran this exact source (sha256 in `gb10.json`) in two fresh processes, with
byte-identical output.

Inputs: 16,384 rows of (a, b, c):

- rows below 4,096: every pair of 64 boundary words for a and b, with c from the same list;
- rows 4,096 to 8,191: the same pairs with random c;
- rows 8,192 to 10,239: b equal to a;
- rows 10,240 to 12,287: each byte of b one more, one less or equal to that of a;
- the other rows: random words.

Controls, all of which must be rejected:

- four wrong rules: vavrg ties rounded up, lane results cut to the lane, lanes of a read unsigned, lanes of b read
  unsigned;
- ten wrong sources, each a single changed form: four lane-signedness, two lane-width and four operation controls.

`vadd2.u32.u32.u32.min`, `vavrg4.s32.s32.s32.sat.add` and `vmax2.u16.u16.u16.add`, which ptxas rejects, must fail
translation.

Not covered here: lane selectors and masks other than the defaults.
