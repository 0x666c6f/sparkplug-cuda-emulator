# hypot of a double

`hypot(x, y)` is the root of x * x + y * y without an overflow or underflow on the way. The last places of the answer depend on the steps, so a library of a host, which may be nearer to the exact root, does not give
those of a GB10. With `device_math.h` the steps are those of CUDA's own function: both numbers are scaled by a power of four from the exponent of the larger one, the sum of the squares is rounded by an fma, and its
root starts from `rsqrt.approx.ftz.f64`, whose bits are in [the notes on PTX](../../docs/PTX_APPROX.md).

| x, y | Answer | |
|---|---|---|
| 4008000000000000, 4010000000000000 | 4014000000000000 | 3 and 4 give 5 |
| 0000000000000001, 0000000000000001 | 0000000000000001 | the least subnormal numbers |
| 0010000000000000, 000FFFFFFFFFFFFF | 0016A09E667F3BCC | both sides of 2^-1022 |
| 1E50000000000000, 1E50000000000000 | 1E56A09E667F3BCD | 2^-538, whose square is 0 |
| 5FF0000000000000, 5FF0000000000000 | 5FF6A09E667F3BCD | 2^512, whose square is infinity |
| 7FE6A09E667F3BCB, 7FE6A09E667F3BCB | 7FEFFFFFFFFFFFFE | just below the largest number |
| 7FE6A09E667F3BCC, 7FE6A09E667F3BCC | 7FF0000000000000 | the next one: overflow |
| 7FEFFFFFFFFFFFFF, 0000000000000001 | 7FF0000000000000 | the largest number: infinity on a GB10, where the exact root is no overflow |
| 7FF0000000000000, 7FF0000000000001 | 7FF0000000000000 | infinity comes before a NaN |
| 3FF0000000000000, FFF0000000000001 | FFF8000000000001 | a NaN gets quiet and keeps its sign and other bits |
| 7FF0000000000001, FFF8000012345678 | 7FF8000000000001 | of two NaNs, once quiet, the lower word |

`pairs.txt` has 1,655 pairs with a GB10's answers: the words of x and y, the answer, and a mark, `number` or `nan`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same, each with and without `-ftz=true`, which has
no part in FP64. The pairs are zeros, subnormal numbers, 1, 3, 4, powers of two whose squares leave the range, both sides of the overflow, infinity and NaNs, against each other; random ones near overflow and underflow,
close to each other and far apart; some whose last place changes if the start of the root is one place off; and 108 of the six largest numbers and their neighbours with 0 and with the least and largest subnormal (GB10 job 2058).

The comparison is bit for bit. `check.py` also holds each of the 1,323 numbers to the exact root, by whole fractions: a GB10 is within two places of it.

```sh
python3 -IB tests/hypot_double/check.py            # this tree
python3 -IB tests/hypot_double/check.py PREFIX     # the include directory of an installed package
bash tests/hypot_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks `hypot` and `std::hypot`. The controls are the expected words with the last bit turned, the root of the plain sum
x * x + y * y in the place of `hypot`, and copies of the header with another rule: a correctly rounded root, no scaling or another one, another rounding of the sum, a shorter step of the root, a start one place
higher or lower, a NaN before infinity, and a NaN without its sign.
