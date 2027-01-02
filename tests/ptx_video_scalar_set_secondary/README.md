# Scalar vset with a secondary operation

`check.py` replays `vset.atype.btype.cmp` with a secondary operation (`.add`, `.min`, `.max`) for u32/s32 a and b and
every comparison (eq, ne, lt, le, gt, ge), 72 forms, through `tools/inline_ptx.py` and `emu/ptx_video_set_secondary.h`.
It compares the emulator with the words of two GB10 runs of the same source (`gb10.json`) and with an exact integer rule
(`oracle.py`).

Rule (PTX ISA 9.5 Section 9.7.17.6): a and b are read by their types and compared exactly; the result is 1 or 0; the
secondary operation adds c or takes the smaller or the larger exactly; the low 32 bits are kept. The ISA does not say how
c is read, since vset has no destination type. GB10 reads c by the type of a, and that rule gives every word of all 72
forms. Reading c as always unsigned, always signed, or by the type of b fails on 24 forms each. With `.add` the two
readings give the same low 32 bits.

Evidence: GB10 jobs 3435 and 3436 ran this exact source (sha256 in `gb10.json`) in two fresh processes, with
byte-identical output.

Inputs: 16,384 rows of (a, b, c). Rows below 4,096 pair every two of 64 boundary words for a and b, including a equal to
b, with c from the same list. Rows 4,096 to 8,191 have the same pairs with random c. The other rows are random words.

Controls, all of which must be rejected:

- Four wrong rules: a read unsigned, b read unsigned, c read unsigned, c read by the type of b.
- Eleven wrong sources, each a single changed form:
  - five compare-signedness controls: three on a or b, and two on how c is read with `.max`;
  - three predicate controls: eq/ne, le/lt and gt/ge;
  - three secondary-operation controls.

`vset.u32.u32.eq.sat.add` and `vset.u16.u16.ne.min`, which ptxas rejects, must fail translation.
