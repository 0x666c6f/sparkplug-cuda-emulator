# Scalar video instructions with mixed operand types

`check.py` replays scalar `vadd`, `vsub`, `vabsdiff`, `vmin` and `vmax` `.dtype.atype.btype`, with and without `.sat`,
for the six u32/s32 type triples whose types are not all the same, through `tools/inline_ptx.py` and
`emu/ptx_video_scalar_mixed.h`. It compares the emulator with the words of two GB10 runs of the same source
(`gb10.json`) and with an exact integer rule (`oracle.py`).

Lowered rule (PTX ISA 9.5 Section 9.7.17): a and b are read as 32-bit words by their types and combined exactly;
`.sat` clamps the result to the destination type; otherwise the low 32 bits are kept.

Evidence:

- GB10 jobs 3650 and 3652, all 60 forms (`generate.py --all`): two fresh processes, byte-identical. The rule gives
  every word of 55 forms.
- GB10 jobs 3655 and 3656, the exact 55-form test source: byte-identical, the same words. The emulator reproduces the
  digest.

The 5 forms in `refused.json` stay refused: `vadd.u32.u32.s32.sat`, `vadd.u32.s32.u32.sat`, `vsub.u32.u32.s32.sat`,
`vabsdiff.u32.u32.s32.sat` and `vabsdiff.u32.s32.u32.sat`. A GB10 gives their low 32 bits where the result is above
the u32 range instead of clamping it.

Inputs: 16,384 rows. Rows below 8,192 pair 64 boundary words for a and b; the other rows are random words.

Controls, all of which must be rejected:

- four wrong rules: `.sat` ignored, `.sat` by the other signedness, a read unsigned, b read unsigned;
- ten wrong sources, each a single changed form: three `.sat`, a destination-signedness, three operand-signedness and
  three operation controls.

Each refused form is refused on its own statement and under `--strict`, and `vadd.u16.u16.s32`, which ptxas rejects,
must fail translation.
