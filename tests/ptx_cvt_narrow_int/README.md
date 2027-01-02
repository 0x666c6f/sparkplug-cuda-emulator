# cvt from 8- and 16-bit integers to FP16, FP32 and FP64 on GB10

`generate.py` writes `cvt_narrow.cu` from `template.cu` with the 32 forms the
translator refused: `cvt.{rn,rz,rm,rp}.f16.{s8,u8}` and
`cvt.{rz,rm,rp}.{f32,f64}.{s8,u8,s16,u16}`. Each runs on all 65,536 words of
its 16-bit source register. GB10 gate 2342 (CUDA 13.5, `-O3 -arch=sm_121a
--fmad=false`) ran it twice in fresh processes with the same 2,097,152 words.

A GB10 takes the low 8 bits of the register for an 8-bit source and all 16 for
a 16-bit one, extends them by the source sign and converts exactly: every such
integer is exact in FP16 (8-bit only), FP32 and FP64, so the rounding mode
changes no result. `oracle.py` states that rule and gives every captured word.

`check.py` translates the generated file and requires the GB10 digest in
`gb10.json` and the rule on every word. Reading signed sources as unsigned
changes 524,288 words and keeping the high byte of an 8-bit source 783,360.
Two wrong sources change 32,768 and 65,280 words, and `cvt.rni.f32.s8` and
`cvt.rzi.f16.u8` stay refused.

To repeat the capture on a GB10:

```sh
python3 tests/ptx_cvt_narrow_int/generate.py cvt_narrow.cu tests/ptx_cvt_narrow_int/template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false cvt_narrow.cu -o cvt_narrow
gpuq run --class dev --owner "$USER" --name ptx-cvt-narrow-int -- ./cvt_narrow cvt_narrow.out 32
sha256sum cvt_narrow.out
```
