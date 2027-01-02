# norm4d of doubles

`norm4d(double, double, double, double)` and `std::norm4d` follow the GB10's sequence of CUDA 13.0 and 13.5, which is the same in both toolkits and with or without `-ftz=true`. Before, the call did not compile.

- Of the `|v|` (`abs` leaves a NaN as it is): their sum in order, the largest `m` by a chain of `max` and the others by `min` (the rules of `fmax` and `fmin` of a double), each scaled by a power of 2 near `1 / m`.
- The sum of squares in fmas from the last `min` on and `m` last, its root from `rsqrt.approx.ftz.f64` refined once, scaled back.
- Where the sum is not above `m` (0, or an infinity), the sum; from an infinite or NaN `m` on, `m`.

## Not covered: which NaN of several

With two or more NaN arguments the answer is a NaN on the GB10 and here, but which of them comes out, with which sign and payload, follows the GB10's register order in the machine code (its `max` and `min` are compare-and-select steps and its adds keep one operand), not a rule of the PTX. The test counts such an answer as the NaN 7FF8000000000000 on both sides; it holds every other answer, a single NaN's payload and sign among them, to the GB10 word for word.

## Evidence

- `capture.cu` built with `-DFN=norm4d -DARITY=4` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 6,000 argument sets with the GB10's answer (zeros, subnormals, 1, 3, 4, powers of 2 whose squares leave the range, the largest numbers, infinities, quiet and signaling NaNs with payloads, both signs, and random words of any exponent).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 2^66; any finite exponent, both signs), 4 words per answer, 16 chunks of 2^20 answers each. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/norm4d_fp64/check.py            # this tree
python3 -IB tests/norm4d_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/norm4d_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that clear a NaN's sign in `abs`, scale or scale back one power of 2 off, take the root without comparing the sum, or take the host's root of the sum of squares. Each is refused.
