# atan2 of a double

`atan2(double, double)` and `std::atan2` of doubles follow the GB10's sequence of CUDA 13.0 and 13.5 for the arctangent of y / x, which is the same in both toolkits (they differ only in padding) and with or without `-ftz=true`. Before, the call went to the host's C library.

- `q = min(|x|, |y|) / max(|x|, |y|)`, rounded once, and atan's series of `q`; `pi/2 - that` (`x >= 0`) or `pi/2 + that` where `|y| > |x|`, else `that` or `pi - that`.
- `pi/4` or `3pi/4` where `|x| = |y|` (not 0), 0 or pi where both are 0, the sign of `y` on the answer; a NaN in either argument gives `|y| + |x|`.

Not covered: with two or more NaN arguments, which NaN comes out depends on the GB10's register order (EMU-DEVICE-MATH-MULTI-NAN-ORDER-01, GPU ISA). Such answers count as the NaN 7FF8000000000000 in the capture and in the check, and are unsupported here, not covered.

## Evidence

- `capture.cu` built with `-DFN=atan2` -DARITY=2 for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, run on a GB10 (gpuq jobs 2731 and 2748): all four give the same words.
- `edges.txt`: 16,155 rows with the GB10's answer.
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any words; from 2^-63 to 2^66, both signs; any finite exponent, both signs), 16 chunks of 2^20 answers each. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/atan2_fp64/check.py            # this tree
python3 -IB tests/atan2_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/atan2_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong (each expected word with its last bit turned, one ulp), and, in Release, copies of the header with `pi/4 and 3pi/4 swapped`, swap the operands, drop the sign of y, or call the host's `atan2`. Each is refused.
