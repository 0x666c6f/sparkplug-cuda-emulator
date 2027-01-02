# sinpi of a double

`sinpi(double)` and `std::sinpi(double)` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile: the C library has no `sinpi`.

- `n` is the nearest whole number to `2x`, ties to even, and `a = pi (x - n/2)` with pi in two parts.
- For an even `n` the sine series of the CUDA runtime's table (`__cudart_sin_cos_coeffs`), for an odd one its cosine series; the answer is negated when the second bit of `n` is set.
- A whole `x` gives `x * 0`: a zero with the sign of `x`, and a NaN for an infinity. `2x` is the high word of `x` plus 2^20, so an infinity wraps to -0 there; its answer is still the NaN.

## Evidence

- `capture.cu` built with `-DFN=sinpi` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 6,416 words with the GB10's answer (each eighth from -40 to 40 and the words beside it, the powers of 2 from 2^-3 to 2^56 and beside them, every exponent, infinities, NaNs with payloads, zeros, subnormals, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; from 2^-13 to 2^8, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/sinpi_fp64/check.py            # this tree
python3 -IB tests/sinpi_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/sinpi_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that take the cosine series for every `n`, give no sign from the second bit, take pi in one part, compute a whole `x`, or call the host's `sin` of `pi x`. Each is refused.
