# erfcx of a double

`erfcx(double)` and `std::erfcx(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `erfcx`.

- Below `|x| = 32`: the polynomial part of [erfc_fp64](../erfc_fp64/README.md) for `|x|`, without its `exp(-a^2)`. From 32 on, and for an infinity or a NaN: `(1/x) / sqrt(pi)` times a series of degree 5 in `1/x^2`, with `1/x` correctly rounded.
- For a negative `x`, `2 exp(x^2) (1 + the rounding error of x^2)` minus that. `exp(x^2)` comes by the series of erfc's `exp(-a^2)`, in two factors of `2^j` from `x^2 = 708.4` on and as an infinity from 745 on.

## Evidence

- `capture.cu` built with `-DFN=erfcx` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 7,765 words with the GB10's answer (each fortieth from 0 to 35, the words beside 32, the negative words where `x^2` is beside 708.4, 709.8 and 745, every second exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/erfcx_fp64/check.py            # this tree
python3 -IB tests/erfcx_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/erfcx_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take the polynomial up to 64, `exp(x^2)` in one factor up to 745, leave out the rounding error of `x^2`, take a negative `x` as a positive one, or put 0.5625 for `1/sqrt(pi)`. Each is refused.
