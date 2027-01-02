# rcbrt of a double

`rcbrt(double)` and `std::rcbrt(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `rcbrt`.

- `|x|` is written as `2^3k m` as in [cbrt_fp64](../cbrt_fp64/README.md), with the same FP32 guess but `-1/3`: `c = 2^(-lg2(m) / 3)`.
- Then `d = 1 - m c^3`, taken with the rounding errors of `m c` and of `c^2`, and `c + c (1/3 + 2/9 d) d`; then `2^-k` back in the exponent and the sign of `x`.
- 0 gives an infinity and an infinity 0, each with the sign of `x`; a NaN gives `x + x` with the sign of `x`.

## Evidence

- `capture.cu` built with `-DFN=rcbrt` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: the 9,600 words of cbrt_fp64 with the GB10's answer.
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/rcbrt_fp64/check.py            # this tree
python3 -IB tests/rcbrt_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/rcbrt_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that leave out the correction step, leave out its 2/9, leave out the rounding error of `m c`, compute 0 and the infinities, or take 1 over the host's `cbrt`. Each is refused.
