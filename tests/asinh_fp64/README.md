# asinh of a double

`asinh(double)` and `std::asinh(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call was the host C library's.

- With `a = |x|`: `log1p(a + a^2 / (1 + sqrt(1 + x^2)))`, the root from `rsqrt.approx.ftz.f64` of `fma(x, x, 1)` refined once and the quotient from `rcp.approx.ftz.f64` refined twice, and the `log1p` of [log1p_fp64](../log1p_fp64/README.md). From 2^62 on, `log1p(a) + ln 2`.
- The answer takes the sign of `x`, a NaN's too.

## Evidence

- `capture.cu` built with `-DFN=asinh` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 3,062 words with the GB10's answer (the high words beside 2^62, 2^512 and 2^-27, every third exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/asinh_fp64/check.py            # this tree
python3 -IB tests/asinh_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/asinh_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that leave out the refinement of the root, take the shortcut from 2^63, give no sign back, leave out ln 2 for a large `x`, or call the host's `asinh`. Each is refused.
