# Scalar video add, subtract and absolute difference (`sm_121a`)

The fifth batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17): 11 scalar forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vadd`, `vsub` and `vabsdiff` on `.u32.u32.u32` and `.s32.s32.s32`, with and without `.sat`, on whole words (`d, a, b`, no byte or half selectors, no secondary operation), except `vadd.u32.u32.u32.sat`.

GB10 GPU job 2861 (two fresh processes, byte-identical) gives the PTX ISA rule: `a` and `b` are read as 32-bit words by the type and combined exactly (`vabsdiff` takes the absolute difference); `.sat` clamps to the range of the destination type and without it the low 32 bits are kept.

## vadd.u32.u32.u32.sat stays refused

`ptxas` 13.0 and 13.5 drop the upper clamp of this one form: they add the zero-extended words in 64 bits and keep the low word when the high word is not negative, which an unsigned sum never is. GB10 GPU job 2857 gave the wrapped sum on all 65,536 rows, 33,047 of which differ from PTX ISA's clamped result. The emulator keeps refusing the form (fail closed) and it is not counted as coverage.

## Inputs

65,536 rows of `a, b, c`: rows below 4,096 take every pair of 64 boundary 32-bit words (0, 1, 2, the 8-, 16-, 30- and 31-bit limits, their negations, complements and `x ^ 0x55555555`); the other rows and `c` are seeded random words.

## Checks

`check.py` regenerates `video_scalar_add.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 11 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact rules written from PTX ISA 9.5;
3. checks that three wrong rules differ on the exact number of words: `b` read unsigned (123,355), `.sat` without the clamp (81,475), the difference without the absolute value (131,236);
4. replaces each of the 11 forms in turn by a wrong sibling and checks that exactly the number of words in `gb10.json` changes, each count also derived from the oracle;
5. checks that `vadd.u16.u16.u16` (rejected by `ptxas`) and `vadd.u32.u32.u32.sat` stay refused.

## Reproducing the GB10 digest

```sh
python3 generate.py video_scalar_add.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_scalar_add.cu -o video
./video out.bin
sha256sum out.bin
```
