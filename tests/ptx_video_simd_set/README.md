# SIMD vset2 and vset4

`check.py` replays `vset2` and `vset4` `.atype.btype.cmp` with and without `.add`, for u32/s32 a and b and every
comparison (eq, ne, lt, le, gt, ge), 96 forms with the default lane selectors and mask, through `tools/inline_ptx.py`
and `emu/ptx_video_simd_set.h`. It compares the emulator with the words of two GB10 runs of the same source (`gb10.json`)
and with an exact integer rule (`oracle.py`).

Rule (PTX ISA 9.5 Section 9.7.17.7): each 16-bit (`vset2`) or 8-bit (`vset4`) lane of a and b is read by the type of
its operand and compared exactly, giving 1 or 0. Without `.add` each result goes into its lane of d; with `.add`, d is c
plus the sum of the lane results, in 32 bits. The rule gives every word of all 96 forms.

Evidence: GB10 jobs 3510 and 3511 ran this exact source (sha256 in `gb10.json`) in two fresh processes, with
byte-identical output.

Inputs: 16,384 rows of (a, b, c):

- rows below 4,096: every pair of 64 boundary words for a and b, with c from the same list;
- rows 4,096 to 8,191: the same pairs with random c;
- rows 8,192 to 10,239: b equal to a;
- rows 10,240 to 12,287: each byte of b one more, one less or equal to that of a;
- the other rows: random words.

Controls, all of which must be rejected:

- three wrong rules: lanes of a read unsigned, lanes of b read unsigned, a whole-word comparison;
- ten wrong sources, each a single changed form: three lane-signedness, two lane-width, three predicate and two `.add`
  controls.

`vset2.u32.u32.eq.sat`, `vset4.u16.u16.lt.add` and `vset2.u32.s32.eq.min`, which ptxas rejects, must fail translation.
