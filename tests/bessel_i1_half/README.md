# cyl_bessel_i1f of a small number: its half, up to 3A214517

For x near 0 `cyl_bessel_i1f(x)` is x / 2. Behind 0.0006151958, for negative x as well, the term x^3 / 16 makes it the next number away from 0.

| x | `cyl_bessel_i1f(x)` | x / 2 | |
|---|---|---|---|
| 3A214516 | 39A14516 | 39A14516 | |
| 3A214517 | 39A14517 | 39A14517 | 0.0006151958: the last one whose answer is its half |
| 3A214518 | 39A14519 | 39A14518 | |
| 3A214519 | 39A1451A | 39A14519 | |
| BA214517 | B9A14517 | B9A14517 | -0.0006151958 |
| BA214518 | B9A14519 | B9A14518 | |

`points.txt` has 16 inputs, the four on each side of the step for both signs, each with the answer of CUDA 13.0 and that of 13.5. They were captured on a GB10 with V13.0.88 and V13.5.79 for `sm_121a`, each with subnormals kept and
with `-ftz=true`; all four captures are the same. The regular test compares 2^20 inputs, mostly each 4,097th word. Its nearest ones are 830 before the step and 3,267 behind it, for negative x 958 and 3,139, so it passes with the step
one input early or late.

```sh
python3 -IB tests/bessel_i1_half/check.py            # this tree
python3 -IB tests/bessel_i1_half/check.py PREFIX     # the include directory of an installed package
bash tests/bessel_i1_half/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `cyl_bessel_i1f` and `cyl_bessel_i1`, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and the function of 13.5. The controls are the expected words with the last
bit turned, and copies of the header in which the step comes one input early or late, or never comes. Each has to be refused for exactly the answers that it changes.
