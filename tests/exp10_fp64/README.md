# exp10 of a double

`exp10(double)` and `std::exp10(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true` (its FP32 comparisons of the high word cannot change under flushing). Before, the call did not compile.

- `j = round(x log2 10)` by the 1.5 * 2^52 trick, `g = x - j log10 2` with log10 2 in two parts, `h = g ln 10` with ln 10 in two parts, and `2^j e^h` by the series that erfc's `exp(-a^2)` uses ([erfc_fp64](../erfc_fp64/README.md)).
- From `|x| = 307.65` on, 0 for a negative `x` and an infinity else, but `2^j` in two factors up to 323.6, so that a subnormal answer is rounded once; a NaN gives `x + x`.

## Evidence

- `capture.cu` built with `-DFN=exp10` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 7,640 words with the GB10's answer (each quarter from -350 to 350, the words and high words beside 307.65 and 323.6, every second exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 512; from 128 to 512, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/exp10_fp64/check.py            # this tree
python3 -IB tests/exp10_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/exp10_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take log10 2 or ln 10 in one part, take `2^j` in one factor up to 323.6, give 0 for a NaN, or call the host's `pow(10, x)`. Each is refused.
