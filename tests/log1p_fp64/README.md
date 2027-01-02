# log1p of a double

`log1p(double)` and `std::log1p(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call was the host C library's, which is 1 or 2 units in the last place away from the GB10 for about 1 in 160 of 1.5 million words that are not NaN (any word, and exponents from 2^-63 to 2^66).

- The high word of `x`, read as an FP32 number, picks the way: from -1.7 to 1.79 (that is, `x` from about -0.2 to 0.667), a series in `2 atanh(x / (2 + x))`; else the logarithm of `1 + x`.
- The second way writes `1 + x` as `2^e m`, with `m` from 0.707 to 1.414, takes `(m - 1) / (m + 1)` with the reciprocal of `rcp.approx.ftz.f64` refined twice, and adds `e ln 2` in two parts.
- -1 gives -infinity, a number below -1 and -infinity a NaN, and a NaN passes as the GPU passes it.

## Evidence

- `capture.cu` built for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 1,012 words with the GB10's answer (zeros, subnormals, ±1 and the numbers beside -1, the high words at both ends of the first way, every fifth exponent, infinities, quiet and signaling NaNs with payloads, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; exponents from 2^-63 to 2^66; from 2^-13 to 2^8), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/log1p_fp64/check.py            # this tree
python3 -IB tests/log1p_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/log1p_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take every number the second way, split at 1.5 in the place of the root of 2, refine the seed once less, leave out the low part of ln 2, or call the host's `log1p`. Each is refused. An exact reciprocal in the place of `rcp.approx.ftz.f64` changes none of these answers, as the refinement makes up for it.
