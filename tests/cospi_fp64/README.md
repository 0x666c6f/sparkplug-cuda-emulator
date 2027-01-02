# cospi of a double

`cospi(double)` and `std::cospi(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile.

- From `|x| = 2^53` on (a whole number), `x` becomes `x * 0`, so an infinity becomes a NaN there. Then `n` is the nearest whole number to `2x`, ties to even, and `a = pi (x - n/2)` with pi in two parts, as in [sinpi_fp64](../sinpi_fp64/README.md).
- With `n + 1` in place of `n`: the cosine series of the CUDA runtime's table for an even `n`, the sine series for an odd one, negated when the second bit of `n + 1` is set. A whole `x` has no case of its own.

## Evidence

- `capture.cu` built with `-DFN=cospi` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 7,074 words with the GB10's answer (the edges of sinpi_fp64, the high words beside 2^53 and the 120 words around 2^52 and 2^53, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/cospi_fp64/check.py            # this tree
python3 -IB tests/cospi_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/cospi_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take the series of sinpi without the quarter, take the sign from `n`, leave out `x * 0` from 2^53 on, end the cosine series at `1 - 2^-53`, or call the host's `cos` of `pi x`. Each is refused.
