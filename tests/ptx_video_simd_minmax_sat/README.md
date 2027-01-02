# SIMD video minimum, maximum and average with .sat (`sm_121a`)

The fourth batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17), 12 forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vmin2`, `vmax2`, `vavrg2`, `vmin4`, `vmax4` and `vavrg4` with `.sat`, each on `.u32.u32.u32` and `.s32.s32.s32`. All take `d, a, b, c` with no lane selectors and the default mask.

GB10 GPU job 2783 (two fresh processes, byte-identical) gives the same rule as without `.sat`, because every result already fits the lane:

- each 16-bit (`2`) or 8-bit (`4`) lane of `a` and `b` is read as signed or unsigned by the type;
- `vmin` and `vmax` give the smaller and the larger lane;
- `vavrg` gives half the exact sum with a tie rounded away from zero;
- every lane of `d` is written, so `c` does not change `d`.

## Inputs

65,536 rows of `a, b, c`: byte 0 of `a` and `b` takes every pair of 8-bit values, the high halves of rows below 4,096 take every pair of 64 boundary 16-bit values, and the other bits and `c` are seeded random words.

## Checks

`check.py` regenerates `video_simd_minmax_sat.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact lane rules;
3. checks that three wrong rules differ on the exact number of words: signed lanes read unsigned (342,177), the average truncated (183,526), the average rounded half up (73,733);
4. replaces each of the 12 forms in turn by a wrong sibling (min for max, unsigned for signed, another operation for the average) and checks that exactly the number of words in `gb10.json` changes, each count also derived from the oracle;
5. checks that two spellings `ptxas` rejects (`vmin2.u16.u16.u16.sat`, `vavrg4` with `.clamp`) stay refused.

## Reproducing the GB10 digest

```sh
python3 generate.py video_simd_minmax_sat.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_simd_minmax_sat.cu -o video
./video out.bin
sha256sum out.bin
```
