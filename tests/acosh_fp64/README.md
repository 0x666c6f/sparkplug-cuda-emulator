# acosh of a double

`acosh(double)` and `std::acosh(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call was the host C library's.

- With `t = x - 1`: `log1p(t + sqrt(x^2 - 1))`, the root from `rsqrt.approx.ftz.f64` of `fma(x, x, -1)` refined twice, and the `log1p` of [log1p_fp64](../log1p_fp64/README.md).
- When the high word of `t` is 0 (`x` is 1), the root counts as 0. When it is above that of 2^52, or `t` is negative or a NaN with its sign, `log1p(t - 1.0000000000000002) + ln 2`: so a number below 1 gives a NaN.

## Evidence

- `capture.cu` built with `-DFN=acosh` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 2,057 words with the GB10's answer (1 and the 64 words on both sides, 1 plus each power of 2 of the fraction, `x - 1` beside 2^52, every third exponent from 1 up, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 1 to 2^67; 1 and the numbers just above it), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py). .

```sh
python3 -IB tests/acosh_fp64/check.py            # this tree
python3 -IB tests/acosh_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/acosh_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that leave out the last refinement of the root, take `x - 1` up to 2^53 the first way, take a root for `x = 1` too, leave out ln 2 for a large `x`, or call the host's `acosh`. Each is refused.
