# rsqrt of a double

`rsqrt(double)` and `std::rsqrt(double)` are `rsqrt.approx.f64` in CUDA 13.0 and 13.5, with and without `-ftz=true`, and give the GB10's words of it: the high-word seed of `rsqrt.approx.ftz.f64` refined once, a subnormal scaled by 2^54 first and its answer by 2^27 after (the GPU ISA lane's model, as in [erfcinv_fp64](../erfcinv_fp64/README.md)). Before, the call did not compile.

- 0 gives an infinity with its sign, an infinity 0, a negative number the NaN FFF8000000000000, and a NaN gets quiet.

## Evidence

- `capture.cu` built with `-DFN=rsqrt` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`: all four give the same words.
- `edges.txt`: 9,334 words with the GB10's answer (each exponent with its least, middle and largest fraction, each subnormal width, infinities, NaNs with payloads, zeros, both signs).
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; any positive word; from 1/4 to 4), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/rsqrt_fp64/check.py            # this tree
python3 -IB tests/rsqrt_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/rsqrt_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong, and, in Release, copies of the header that leave the seed unrefined, take the seed alone, do not scale a subnormal, give 0 for a negative number, or take 1 over the host's `sqrt`. Each is refused.
