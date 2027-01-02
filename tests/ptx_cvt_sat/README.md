# Float-to-integer cvt with .sat on GB10

`generate.py` writes `cvt_sat.cu` from `template.cu`: the 80 float-to-integer
`cvt` forms with `.sat` that the translator refused, each next to the same form
without `.sat`.

- FP32 to s8, u8, s16 and u16 in the four integer rounding modes, with and without `.ftz` (32 forms)
- FP64 to the same four types (16 forms)
- FP16 to all eight integer types (32 forms)

Inputs: every high half of FP32 and every top 16 bits of FP64, each with four
low parts, 512 words around each integer limit and tie of these types, and all
65,536 FP16 words. GB10 gate 2337 (CUDA 13.5, `-O3 -arch=sm_121a --fmad=false`)
ran it twice in fresh processes with the same 31,354,880 words. On every row,
each `.sat` form gives exactly the word of its plain form: a GB10 already clamps
float-to-integer results to the destination type, so `.sat` changes nothing.
The translator therefore lowers each `.sat` form with its plain form.

`check.py` translates the generated file, compares the emulator's words with
the GB10 digest in `gb10.json`, checks that each `.sat` column equals its plain
column, and requires that three wrong sources change 6,264, 138,818 and 511
words: round-to-nearest as truncation for s8 from FP32, u16 as s16 from FP64,
and FP32 `.ftz` dropped for u8 rounding up. It also requires that
`cvt.rni.ftz.sat.s8.f64`, `cvt.rni.ftz.sat.s8.f16` and `cvt.rni.sat.s8.s16` stay refused.

To repeat the capture on a GB10:

```sh
python3 tests/ptx_cvt_sat/generate.py cvt_sat.cu tests/ptx_cvt_sat/template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false cvt_sat.cu -o cvt_sat
gpuq run --class dev --owner "$USER" --name ptx-cvt-sat -- ./cvt_sat cvt_sat.out
sha256sum cvt_sat.out
```
