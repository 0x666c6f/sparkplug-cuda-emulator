# expm1 of a double

`expm1(double)` and `std::expm1(double)` follow the GB10's sequence of CUDA 13.0 and 13.5 for e^x - 1, which is the same in both toolkits (they differ only in padding) and with or without `-ftz=true` (FP64 operations do not flush). Before, the call went to the host's C library.

- From `|x| = 0.4055` on, `j = round(x log2 e)`, `h = x - j ln 2` with ln 2 in two parts, and `2^j (e^h - 1) + (2^j - 1)` with `e^h - 1 = h + h^2 p(h)` (degree 10); below 0.4055 the same series of `x` itself; for `j = 1024`, `2^1023` and the sum doubled.
- A high word of 0 gives `x` (zeros and the smallest subnormals); `x <= -53` (the high word read as FP32) gives -1, `x >= 709.78` an infinity, a NaN `x + x`.

## Evidence

- `capture.cu` built with `-DFN=expm1` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, run on a GB10 (gpuq job 2601): all four give the same words.
- `edges.txt`: 12,622 words with the GB10's answer: zeros, subnormals, infinities, NaNs with payloads, three words of every exponent, and the words beside each high-word constant that the sequence compares with, all with both signs.
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any word; from 2^-63 to 512; from 128 to 512, both signs), 16 chunks of 2^20 words each, 50,331,648 words in all. The emulator gives all of them; the test asks the first chunk of each in Debug and two in Release, with [fp64_replay](../fp64_replay/replay.py).

```sh
python3 -IB tests/expm1_fp64/check.py            # this tree
python3 -IB tests/expm1_fp64/check.py PREFIX     # the include directory of an installed package
bash tests/expm1_fp64/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

The controls are the answers made wrong (each expected word with its last bit turned, one ulp), and, in Release, copies of the header with `the series from |x| = 0.4055 on`, `-1 for a NaN`, subtract one after computing a rounded exponential, or call the host's `expm1`. Each is refused.
