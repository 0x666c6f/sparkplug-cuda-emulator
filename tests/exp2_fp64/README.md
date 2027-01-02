# exp2 of a double

`exp2(double)` and `std::exp2(double)` follow the GB10's sequence of CUDA 13.0 and 13.5 for 2^x, which is the same in both toolkits (they differ only in padding) and with or without `-ftz=true` (FP64 operations do not flush). Before, the call went to the host's C library.

- `j = x` rounded to a whole number by the 1.5 * 2^52 trick, `f = x - j`, `h = f ln 2` with ln 2 in two parts, and `2^j e^h` by the polynomial of exp.
- From `|x| = 1022` on, `2^j` in two factors up to 1075, then 0 for a negative `x` and an infinity else; a NaN gives `x + x`.

## Evidence

- `capture.cu` built with `-DFN=exp2` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, run on a GB10 (gpuq job 2601): all four give the same words.
- `edges.txt`: 12,402 words with the GB10's answer: zeros, subnormals, infinities, NaNs with payloads, three words of every exponent, and the words beside each high-word constant that the sequence compares with, all with both signs.
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 512; from 128 to 512, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/exp2_fp64/check.py            # this tree
python3 -IB tests/exp2_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/exp2_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong (each expected word with its last bit turned, one ulp), and, in Release, copies of the header with `ln 2 in one part`, `one factor of 2^j up to 1075`, move the zero cutoff one high-word step earlier, or call the host's `exp2`. Each is refused.
