# erfc of a double

`erfc(double)` and `std::erfc(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call was the host C library's.

- For `a = |x|`: a polynomial of degree 22 in `z = (a - 4) / (a + 4)`, over `1 + 2a`, times `exp(-a^2)`. Each quotient comes from `rcp.approx.ftz.f64` refined twice and corrected once.
- `exp(-a^2)` is the sequence's own: `s = -a^2` rounded, `2^j e^h` with `h = s - j ln 2` (ln 2 in two parts) by a series, `2^j` in two factors so that a subnormal answer is rounded once, times 1 plus the rounding error of `s`.
- Above 27.25 the answer is 0; for a negative `x`, 2 minus it. An infinity gives 0 or 2, a NaN `x + x`.

## Evidence

- `capture.cu` built with `-DFN=erfc` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 6,768 words with the GB10's answer (each fortieth from 0 to 30, the words beside 27.25 and the other ends, every second exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/erfc_fp64/check.py            # this tree
python3 -IB tests/erfc_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/erfc_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that give 0 from 26.5 on, leave out the rounding error of `a^2`, leave the quotient over `1 + 2a` uncorrected, do not take a negative `x` from 2, or call the host's `erfc`. Each is refused. A cut at 27.5 in the place of 27.25 changes no answer, as `exp(-a^2)` is 0 there.
