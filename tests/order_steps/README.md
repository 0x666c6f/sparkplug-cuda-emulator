# jnf and ynf of small numbers

`jnf(n, x)` goes to 0 for x to 0, and `ynf(n, x)` to -infinity. The higher the order, the larger the x where they get there. In CUDA 13.0 `jnf` of order 2 and more is NaN at 0 and near it; 13.5 gives 0 or the small value.

| Order, x | `jnf`, 13.0 | `jnf`, 13.5 | `ynf` | |
|---|---|---|---|---|
| 2, 1AB504F3 | 7FFFFFFF | 00000000 | FF800000 | 7.4868e-23: the last 0 of 13.5 |
| 2, 1AB504F4 | 7FFFFFFF | 00000001 | FF800000 | with `-ftz=true` still 0 |
| 2, 1F906EBA | 7FFFFFFF | 000517CC | FF800000 | 6.1170e-20: the last -infinity |
| 2, 1F906EBB | 7FFFFFFF | 000517CC | FF7FFFFE | |
| 2, 243937B0 | 7FFFFFFF | 07860188 | F61BAB9B | 4.0163e-17: the last NaN of 13.0 |
| 2, 243937B1 | 07860188 | 0786018A | F61BAB99 | |
| 3, A5056A3B | 7FFFFFFF | 80000000 | 7FFFFFFF | -1.1572e-16: the last NaN of 13.0 |
| 3, A5056A3C | 80000000 | 80000000 | 7FFFFFFF | -0 |

`points.txt` has a GB10's answers for 292 inputs of the orders 2, 3, 4, 5, 6, 8, 10, 16, 20 and 32: three on each side of each change between NaN, 0, infinity, subnormal and normal numbers, for orders 2 and 3 with both signs.
Each line has the order and the word of x, then `jnf` and `ynf`, each of CUDA 13.0 (V13.0.88) with subnormals kept and with `-ftz=true`, and the same of 13.5 (V13.5.79), for `sm_121a`.

`tests/device_math` compares 2^20 pairs of an order and a number, but of the small numbers it takes a few at random. For order 2 the nearest one to the last NaN of 13.0 is 1,941,060 numbers before it, and 185,949 behind it. So it passes
with each of these changes one input early or late.

```sh
python3 -IB tests/order_steps/check.py            # this tree
python3 -IB tests/order_steps/check.py PREFIX     # the include directory of an installed package
bash tests/order_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name and without the f, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and that of 13.5. The controls are the expected words with the last
bit turned, and copies of the header in which each change comes one input early or one input late. Each has to be refused for exactly the answers that it changes: with subnormals kept 126 of 1,752, with `-ftz=true` 86.
