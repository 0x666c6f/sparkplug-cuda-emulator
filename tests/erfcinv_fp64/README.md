# erfcinv of a double

`erfcinv(double)` and `std::erfcinv(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `erfcinv`.

- From 0.000965 to 1.99903: the middle polynomial of [erfinv_fp64](../erfinv_fp64/README.md) in `-3.125 - L`, `L = log(x (2 - x))` as erfinv takes its logarithm, times `1 - x` (one fma).
- Else `y` is `x` below 1 and `2 - x` from 1 on, `t = 1 / sqrt(-log y)`. From `y = 2^-333` on: the root from `rsqrt.approx.ftz.f64` refined once, the logarithm of erfinv, and a quotient of two polynomials of degree 7 in it. Below, and for 0, a negative `y` or a NaN: the root from `rsqrt.approx.f64` (the GPU ISA lane's model), the logarithm of [log1p_fp64](../log1p_fp64/README.md), and a quotient of degree 4. The answer is negated from `x = 1` on.
- A NaN keeps its sign through both negations of that tail: the GB10 gives `FFF8000000000000` for a negative `x` and keeps the sign of a NaN `x`.

## Evidence

- `capture.cu` built with `-DFN=erfcinv` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 2,773 words with the GB10's answer (each power of 2 down to the least subnormal, every exponent below 2, the words beside both ends of the middle range, 1, 2 and 2^-333, the words just below 2, infinities, NaNs with payloads, zeros, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2; any exponent below 1 or just below 2), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/erfcinv_fp64/check.py            # this tree
python3 -IB tests/erfcinv_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/erfcinv_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that start the middle range at 2^-9, take the far tail up to 2^-301, leave the near root unrefined, turn a NaN's sign at the end, or put 1.3125 in the far quotient. Each is refused.
