# erfinv of a double

`erfinv(double)` and `std::erfinv(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `erfinv`.

- `L = log(1 - x^2)`, with `1 - x^2` from one fma, written as `2^e m` with an even `e` and `m` from 1/2 to 2, and `2 atanh((m - 1) / (m + 1))` by a series, the quotient from `rcp.approx.ftz.f64` refined twice and corrected once.
- Down to `L = -6.25`, a polynomial of degree 22 in `-3.125 - L`; below, with `s = sqrt(-L)`, one of degree 18 in `s - 3.25`, and from `s = 4` on one of degree 16 in `s - 5`. The answer is `x` times the polynomial.
- `x = ±1` gives an infinity with the sign of `x`; a larger `|x|` gives `x` times the NaN FFF8000000000000; a NaN gives `x * x`.

## Evidence

- `capture.cu` built with `-DFN=erfinv` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 8,878 words with the GB10's answer (the 2,000 words below 1 and each power of 2 below it, the words beside `L` = -1, -3.125, -6.25, -6.375, -6.5, -16 and its neighbours, every exponent below 1, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 1; just below 1, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/erfinv_fp64/check.py            # this tree
python3 -IB tests/erfinv_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/erfinv_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take the middle polynomial down to -6.375, the far one from `s = 4.5`, leave out the corrected quotient of the logarithm, give a NaN for 1, or round the last coefficient of the middle polynomial to FP32. Each is refused.
