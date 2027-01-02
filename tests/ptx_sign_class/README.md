# abs, neg, copysign and testp on GB10

`sign.cu` runs 20 PTX forms on 262,144 rows: every sign, exponent and top of the
fraction of FP32 and FP64 with four low parts, and sign donors from a separate
stream. GB10 gates 2301 and 2307 (CUDA 13.5, `-O3 -arch=sm_121a --fmad=false`)
each ran it twice in fresh processes and gave the same 4,194,304 words, whose
SHA-256 is in `gb10.json`.

| PTX | What a GB10 does |
|---|---|
| `abs.f32`, `neg.f32`, with or without `.ftz` | Clears or flips the sign. Every NaN becomes `0x7fffffff`. `.ftz` makes a subnormal input a zero of the same sign first. |
| `abs.f64`, `neg.f64` | Clears or flips the sign. A NaN is quieted and keeps its own sign, also for `neg`. |
| `copysign.f32`, `copysign.f64` | `copysign d, a, b` is `b` with the sign of `a`. All other bits of `b` stay, NaN payloads and signaling bits included. |
| `testp.{finite,infinite,number,notanumber,normal,subnormal}.{f32,f64}` | The classes of IEEE 754, except that `normal` holds for zero as well: not NaN, not infinite, not subnormal. |

`oracle.py` states these rules independently of the emulator and gives every
word of the capture. `check.py` translates `sign.cu` with `tools/inline_ptx.py`,
compares the emulator's words with the GB10 digest and with the rules, and
requires that

- the IEEE 754 sign operations without NaN handling differ in 4,302 words,
  a canonical NaN for `copysign.f32` in 1,021 and `normal` without zero in 2;
- three wrong sources (copysign operands swapped, `neg.f64` as `abs.f64`,
  `testp.normal` as `testp.finite`) change 262,144, 131,009 and 1,022 words;
- `abs.ftz.f64`, `neg.ftz.f64`, `copysign.ftz.f32` and `testp.normal.f16` are refused.

To repeat the capture on a GB10:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false tests/ptx_sign_class/sign.cu -o sign
gpuq run --class dev --owner "$USER" --name ptx-sign-class -- ./sign sign.out
sha256sum sign.out
```
