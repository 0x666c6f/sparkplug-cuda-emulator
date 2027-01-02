# tgamma of a double

`tgamma(double)` and `std::tgamma(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true` (its FP32 comparisons of the high word cannot change under flushing). Before, the call was the host C library's.

- From 0 to 4 (the high word read as FP32 picks the steps): the factors `x - 1`, `x - 2`, `x - 3` down to `[0.5, 1.5)`, and `1 / Gamma` there by a polynomial of degree 15.
- From 4 to 171.6: Stirling's formula, `e^((x - 1/2) log x - x) sqrt(2 pi) (1 + S(1/x))`, with `log x` and the exponent in double-double arithmetic and `e^d` in two factors of `2^j` near the end of the range; then an infinity.
- Below 0: a NaN for a whole `x`. From -4 to 0, the factors up and the same polynomial. Down to -185, the reflection `pi / (sin(pi x) |x| Gamma(|x|))` with the sine of [sinpi_fp64](../sinpi_fp64/README.md) and `|x|^(|x| - 1/2)` by a pow in double-double arithmetic, taken in two halves from -143.125 on. Below -185, a zero with the sign of Gamma there.
- A NaN gives `x + x`.

## Evidence

- `capture.cu` built with `-DFN=tgamma` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 7,126 words with the GB10's answer (each quarter from -200 to 200 and the words beside it, the ends 0.5 to 4, 143.125, 171.6 and 185 and beside them, the halves and quarters below -1, every second exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 256; from 1/4 to 32, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/tgamma_fp64/check.py            # this tree
python3 -IB tests/tgamma_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/tgamma_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take Stirling's formula from 3.5, the pow in one factor down to -185, give the zeros below -185 the other sign, leave out the low part of the logarithm, or call the host's `tgamma`. Each is refused.
