# normcdf of a double

`normcdf(double)` and `std::normcdf(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile.

- `|x|` is cut at 38.5. `u = -x / sqrt(2)` as a sum `h + l` with `1/sqrt(2)` in two parts, then `erfc(u)` by the sequence of [erfc_fp64](../erfc_fp64/README.md), and half of it.
- Below `x = -1` (high word from BFF00001), `erfc(u)` is corrected for `l` by its slope: `e + (-2 u e) (h - u + l)`.
- A NaN keeps its sign: the GB10's `neg.f64` of `h` leaves it.

## Evidence

- `capture.cu` built with `-DFN=normcdf` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 8,276 words with the GB10's answer (each fortieth from -42.5 to 42.5, the words beside 38.5, 1 and the ends of erfc, every second exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 128; from 1/4 to 64, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/normcdf_fp64/check.py            # this tree
python3 -IB tests/normcdf_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/normcdf_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that cut at 30, leave out the correction by the slope, take `-x / sqrt(2)` in one part, turn a NaN's sign, or take half the host's `erfc`. Each is refused. The cut at 38.5 itself changes no answer: beyond it the answer is already 0 or 1.
