# SIMD video subtract with .sat and absolute difference (`sm_121a`)

The second batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17), 12 forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vsub2` and `vsub4` with `.sat`, and `vabsdiff2` and `vabsdiff4` with and without `.sat`, each on `.u32.u32.u32` and `.s32.s32.s32`. All take `d, a, b, c` with no lane selectors and the default mask.

GB10 GPU job 2604 (two fresh processes, byte-identical) gives one rule:

- each 16-bit (`2`) or 8-bit (`4`) lane of `a` and `b` is read as signed or unsigned by the type;
- the lanes are subtracted exactly, and `vabsdiff` takes the absolute value of the difference;
- `.sat` clamps to the lane range of the type and without it the result is cut to the lane;
- every lane of `d` is written, so `c` does not change `d`.

## Inputs

65,536 rows of `a, b, c`: byte 0 of `a` and `b` takes every pair of 8-bit values, the high halves of rows below 4,096 take every pair of 64 boundary 16-bit values, and the other bits and `c` are seeded random words.

## Checks

`check.py` regenerates `video_simd_absdiff.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact lane rules written from PTX ISA 9.5;
3. checks that three wrong rules differ on the exact number of words: `b` read unsigned (315,620), `.sat` without the clamp (256,656), the difference without the absolute value (440,985);
4. checks that two wrong sources change the exact number of words (`gb10.json`);
5. checks that two spellings `ptxas` rejects (`vabsdiff2.u16.u16.u16`, `vabsdiff4` with `.clamp`) stay refused.

The other video forms (`vavrg`, `vmin`, `vmax`, the scalar `vadd` family, `vshl`, `vshr`, `vmad`, `vset`, lane selectors, masks and secondary operations) stay refused until their own GB10 capture.

## Reproducing the GB10 digest

```sh
python3 generate.py video_simd_absdiff.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_simd_absdiff.cu -o video
./video out.bin
sha256sum out.bin
```
