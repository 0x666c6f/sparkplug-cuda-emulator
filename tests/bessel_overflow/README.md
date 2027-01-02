# cyl_bessel_i0f, cyl_bessel_i1f and y1f beside their first infinity

The modified Bessel functions grow like e^x, and overflow a little behind `expf`. `y1f` goes to -infinity for x to 0, and gets there among the subnormal numbers.

| Function | Input | CUDA 13.0 | CUDA 13.5 | |
|---|---|---|---|---|
| `cyl_bessel_i0f` | 42B7CD31, C2B7CD31 | 7F7FFFF9 | 7F7FFFFD | 91.900764 and -91.900764: the last finite answer |
| `cyl_bessel_i0f` | 42B7CD32, C2B7CD32 | 7F800000 | 7F800000 | infinity from here on |
| `cyl_bessel_i1f` | 42B7D001 | 7F7FFF86 | 7F7FFF86 | 91.90626: the last finite answer |
| `cyl_bessel_i1f` | 42B7D002 | 7F800000 | 7F800000 | infinity, for negative x -infinity |
| `y1f` | 00145F30 | FF800000 | FF800000 | 1.870857e-39: the last infinity |
| `y1f` | 00145F31 | FF7FFFF8 | FF7FFFF8 | with `-ftz=true` still FF800000, since x is 0 |

`points.txt` has a GB10's answers for 44 inputs: the function, the word of x, the answers of CUDA 13.0 with subnormals kept and with `-ftz=true`, the same of 13.5, and `last` at the last input before a step. There are four inputs
on each side of each step, and four further ones, the nearest that the regular test has. They were captured with V13.0.88 and V13.5.79 for `sm_121a`.

The regular test compares 2^20 inputs, mostly each 4,097th word. The last one before the first infinity of `cyl_bessel_i0f` is 504 inputs away from it, so it passes with an overflow that comes 503 inputs early.

```sh
python3 -IB tests/bessel_overflow/check.py            # this tree
python3 -IB tests/bessel_overflow/check.py PREFIX     # the include directory of an installed package
bash tests/bessel_overflow/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name and without the f, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and that of 13.5. The controls are the expected words with the last
bit turned, and copies of the header in which each step comes one input early or late, or `cyl_bessel_i0f` is infinite from 503 inputs earlier on. Each has to be refused for exactly the answers that it changes.
