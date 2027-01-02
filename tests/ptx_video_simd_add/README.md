# SIMD video add and subtract (`sm_121a`)

The first batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17), 12 forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vadd2`, `vsub2`, `vadd4` and `vsub4` on `.u32.u32.u32` and `.s32.s32.s32`, and `vadd2` and `vadd4` with `.sat`. All take `d, a, b, c` with no lane selectors and the default mask.

GB10 GPU job 2546 (two fresh processes, byte-identical) gives one rule:

- each 16-bit (`2`) or 8-bit (`4`) lane of `a` and `b` is read as signed or unsigned by the type;
- the lanes are added or subtracted exactly; `.sat` clamps to the lane range of the type and without it the result is cut to the lane;
- every lane of `d` is written, so `c` does not change `d`.

`ptxas` builds these from integer instructions (`PRMT`, `IADD`, `I2I.*.SAT`); there is no video unit involved.

## Inputs

65,536 rows of `a, b, c`: byte 0 of `a` and `b` takes every pair of 8-bit values, the high halves of rows below 4,096 take every pair of 64 boundary 16-bit values, and the other bits and `c` are seeded random words.

## Checks

`check.py` regenerates `video_simd_add.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact lane rules written from PTX ISA 9.5;
3. checks that three wrong rules differ on the exact number of words: `b` read unsigned (110,538), `.sat` without the clamp (182,558), `c` merged into `d` (783,168);
4. checks that two wrong sources change the exact number of words (`gb10.json`);
5. checks that two spellings `ptxas` rejects (`vadd2.u16.u16.u16`, `vsub4` with `.clamp`) stay refused.

`installed.py` (`inline_ptx_video_simd_add_installed`) installs the build with `cmake --install`, moves the package to a new path with a space in it, and repeats checks 1 to 3 and the `vadd2.s32.sat as u32` wrong source with only the package headers and `libcuda_emulator_sim.a`. The preprocessor dependency list must name the installed `ptx_video.h` and no header from this checkout. A `.sat` without the low clamp in the installed header fails it on the GB10 digest.

The other video forms (`vsub2`/`vsub4` with `.sat`, `vabsdiff`, `vavrg`, `vmin`, `vmax`, the scalar `vadd` family, `vshl`, `vshr`, `vmad`, `vset`, lane selectors, masks and secondary operations) stay refused until their own GB10 capture.

## Reproducing the GB10 digest

```sh
python3 generate.py video_simd_add.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_simd_add.cu -o video
./video out.bin
sha256sum out.bin
```
