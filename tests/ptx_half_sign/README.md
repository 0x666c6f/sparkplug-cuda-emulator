# abs and neg on FP16 and BF16 on GB10

`half_sign.cu` runs the 12 forms `abs` and `neg` on `.f16` (with and without
`.ftz`) and `.bf16`, scalar and `x2`, on all 65,536 words; the high lane of a
pair walks the same words in another order. GB10 gate 2347 (CUDA 13.5, `-O3
-arch=sm_121a --fmad=false`) ran it twice in fresh processes with the same
786,432 words.

A GB10 clears or flips the sign bit of each lane. Every NaN becomes `0x7fff`,
FP16 and BF16 alike, whatever its sign or payload. `.ftz` first makes a
subnormal FP16 a zero of the same sign. `oracle.py` states those rules and
gives every captured word.

`check.py` translates the file and requires the GB10 digest in `gb10.json` and
the rules on every word. Plain IEEE sign operations on NaNs change 25,809 words
and FP16 `.ftz` without the flush 12,140. Two wrong sources change 2,046 and
3,538 words, and `abs.ftz.bf16` and `neg.ftz.bf16x2`, which ptxas rejects, stay refused.

To repeat the capture on a GB10:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false tests/ptx_half_sign/half_sign.cu -o half_sign
gpuq run --class dev --owner "$USER" --name ptx-half-sign -- ./half_sign half_sign.out
sha256sum half_sign.out
```
