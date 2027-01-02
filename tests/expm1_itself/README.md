# expm1f where the answer for a small number first is not the number itself

For x near 0 `expm1f(x)`, which is e^x - 1, is x. From about 8.43e-8 on it is the next larger number, and CUDA 13.5 gets there two numbers earlier than 13.0.

| x | CUDA 13.0 | CUDA 13.5 |
|---|---|---|
| 33B504F1 (8.429368e-8) | 33B504F1 | 33B504F1 |
| 33B504F2 | 33B504F2 | 33B504F3 |
| 33B504F3 | 33B504F3 | 33B504F4 |
| 33B504F4 (8.42937e-8) | 33B504F5 | 33B504F5 |
| B3B504F1 (-8.429368e-8) | B3B504F1 | B3B504F1 |
| B3B504F2 | B3B504F2 | B3B504F1 |
| B3B504F3 | B3B504F3 | B3B504F2 |
| B3B504F4 (-8.42937e-8) | B3B504F3 | B3B504F3 |

`points.txt` has a GB10's answers for 22 inputs, 33B504EE to 33B504F8 with both signs: the word of x, the answer of CUDA 13.0 (V13.0.88) and that of 13.5 (V13.5.79), for `sm_121a`. Both give the same with `-ftz=true`. 13.5 also has
the next number as its answer for a few x around 2^-24, which `tests/fast_math` covers.

The regular test compares 2^20 inputs, mostly each 4,097th word. The nearest ones are 2,520 numbers before 33B504F4 and 1,577 behind it, so it passes with the place one input early or late, and with that of the other CUDA.

```sh
python3 -IB tests/expm1_itself/check.py            # this tree
python3 -IB tests/expm1_itself/check.py PREFIX     # the include directory of an installed package
bash tests/expm1_itself/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `expm1f`, `expm1` and `std::expm1`, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and `Device<...>::expm1<13050>`. The controls are the expected words with the
last bit turned, and copies of the header with the place one input earlier or later, or with each CUDA at the other's place. Each has to be refused for exactly the answers that it changes.
