# normcdfinv of a double

`normcdfinv(double)` and `std::normcdfinv(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `normcdfinv`.

- `e = erfcinv(x + x)` by the sequence of [erfcinv_fp64](../erfcinv_fp64/README.md), then `-sqrt(2) e` with `sqrt(2)` in two parts, plus 0, which makes a -0 a +0.

## Evidence

- `capture.cu` built with `-DFN=normcdfinv` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 2,750 words with the GB10's answer (each power of 2 down to the least subnormal, every exponent below 2, the words beside both ends of erfcinv's middle range for `2x`, 1/2, 1 and 2^-334, the words just below 1, infinities, NaNs with payloads, zeros, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2; any exponent below 1 or just below 1), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/normcdfinv_fp64/check.py            # this tree
python3 -IB tests/normcdfinv_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/normcdfinv_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take `sqrt(2)` in one part, add no 0, take erfcinv of `x`, start erfcinv's middle range at 2^-9, or turn a NaN's sign at the end of erfcinv. Each is refused.
