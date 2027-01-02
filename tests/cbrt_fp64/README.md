# cbrt of a double

`cbrt(double)` and `std::cbrt(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call was the host C library's.

- `|x|` is written as `2^3k m`, with `k` the nearest whole number to `(e - 1022) / 3` in FP32 and `m` from 1/4 to 4; a subnormal is scaled by 2^54 first.
- The guess is `2^(lg2(m) / 3)` by the GB10's FP32 units `lg2.approx.ftz.f32` and `ex2.approx.ftz.f32`; then one step of Halley's in FP64, `c + c (m - c^3) / (2c^3 + m)`, the quotient from `rcp.approx.ftz.f64` refined twice; then `2^k` back in the exponent and the sign of `x`.
- 0, an infinity and a NaN give `x + x`.

## Evidence

- `capture.cu` built with `-DFN=cbrt` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 9,600 words with the GB10's answer (every exponent with two fractions, the cubes of 1 to 199 and their neighbours, subnormals of each width, infinities, NaNs with payloads, zeros, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/cbrt_fp64/check.py            # this tree
python3 -IB tests/cbrt_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/cbrt_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that leave out the step of Halley's, refine the quotient once less, do not scale a subnormal, compute 0 and the infinities in the place of `x + x`, or call the host's `cbrt`. Each is refused.
