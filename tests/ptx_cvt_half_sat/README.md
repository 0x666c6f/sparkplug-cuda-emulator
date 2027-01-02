# FP32 to FP16 cvt with .sat on GB10

`half_sat.cu` runs `cvt.{rn,rz,rm,rp}[.ftz][.sat].f16.f32`, 16 forms of which
the 8 with `.sat` were refused by the translator, on 271,360 FP32 inputs:
every high half with four low parts and 512 words around 0, 0.5, 1, the FP16
subnormal and normal limits and their halves, with both signs. GB10 gate 2348
(CUDA 13.5, `-O3 -arch=sm_121a --fmad=false`) ran it twice in fresh processes
with the same output.

On every input, the `.sat` word is the plain word clamped: NaN and every
negative FP16 word, `-0` included, become `+0`, and 1.0 or more becomes 1.0.
The translator lowers `.sat` that way on top of the plain conversion.

`check.py` translates the file, requires the GB10 digest in `gb10.json` and
the clamp on every row, and requires that keeping `-0` would differ in 320,520
words and keeping NaN in 12,272. Two wrong sources change 7,053 and 203,262
words, and `cvt.rn.sat.bf16.f32` and `cvt.rni.sat.f16.f32`, which ptxas
rejects, stay refused.

To repeat the capture on a GB10:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false tests/ptx_cvt_half_sat/half_sat.cu -o half_sat
gpuq run --class dev --owner "$USER" --name ptx-half-sat -- ./half_sat half_sat.out
sha256sum half_sat.out
```
