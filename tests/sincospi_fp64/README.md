# sincospi of a double

`sincospi(double, double*, double*)` follows the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile.

- The start of [cospi_fp64](../cospi_fp64/README.md): `x * 0` from `|x| = 2^53` on, `n` and `a`. Both series of the CUDA runtime's table; for an odd `n` they swap and the cosine gets the negated sine. Both are negated, by their sign bits, when the second bit of `n` is set.
- The cosine gets `+ 0`, which makes a -0 a +0; the sine of a whole `x` is `x * 0`.

## Evidence

- `capture.cu` built with `-DPART=0` (the sine) and `-DPART=1` (the cosine) for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four builds of each give the same words.
- `edges-sin.txt`, `edges-cos.txt`: the 7,074 words of cospi_fp64 with the GB10's sine and cosine.
- `families-sin.txt`, `families-cos.txt`: the sha256 of the GB10's answers for the 3 families of `words.h`, 16 chunks of 2^20 words each, 50,331,648 words for each answer. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py), once for each answer (`sincospi_sin` and `sincospi_cos` in `words.h`).

```sh
python3 -IB tests/sincospi_fp64/check.py            # this tree
python3 -IB tests/sincospi_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/sincospi_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that give no sign from the second bit of `n` or take pi in one part (both answers); for the sine, no swap for an odd `n` or a computed sine of a whole `x`; for the cosine, no `x * 0` from 2^53 on, no negated sine after the swap, or no `+ 0`. Each is refused. `x * 0` from 2^53 on changes no sine, since a whole `x` gives `x * 0` anyway.
