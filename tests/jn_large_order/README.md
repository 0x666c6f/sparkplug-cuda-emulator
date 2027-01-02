# jnf for orders above 2,000

For numbers up to the order, `jnf(n, x)` comes down from order n + floor(sqrt(40 n)), made even. CUDA 13.0 multiplies n by 40 in 32 bits and 13.5 in 64. From n = 107,374,183 on, 40 n is 2^32 or more: 13.0 has 24 left of it there, starts 4 orders above n in place of 65,536, and
its answer is another one. `tests/device_math` has no order above 2,000, where the two products are the same.

`points.txt` has the order, the word of x, and a GB10's answers of CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`. They are the same with and without `-ftz=true`.

| Order | x | CUDA 13.0 | CUDA 13.5 | |
|---|---|---|---|---|
| 107,374,182 | 4CCCCCCC (107,374,176) | 3A740E38 | 3A740E38 | the last order whose product fits |
| 107,374,183 | 4CCCCCCC | 37B38BEF (2.14e-5) | 3A7393E7 (9.29e-4) | the next one |
| 107,374,183 | CCCCCC91 (-107,373,704) | B6E5F114 | B986F549 | |

The other rows are below and above x = n + 1, where the method changes, for the orders 2,001 and 65,536, and at 2^24 + 1, the first order that no float has.

```sh
python3 -IB tests/jn_large_order/check.py            # this tree
python3 -IB tests/jn_large_order/check.py PREFIX     # the include directory of an installed package
bash tests/jn_large_order/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone. An answer of an order takes as many steps as the order, a second or so for the largest ones, so the Debug builds stay below 2^24. The controls are each expected word with its last bit turned, headers in which one CUDA
multiplies as the other does (2 of 24 answers), and one that gives the order below (all 24).

Not compared: `ynf` for such orders, and orders above 107,374,183.

The test asks `jnf` with `CUDA_EMU_MATH_TOOLKIT=13000`, which makes the names those of 13.0 (by default they are 13.5's), and `Device<...>::jn<13050>`.
