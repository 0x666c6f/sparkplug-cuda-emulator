# cyl_bessel_i1f at three steps behind the first one

`cyl_bessel_i1f(x)` of a small number is x / 2, then the number after it, and so on. `points.txt` has a GB10's answers for 48 inputs, the four on each side of three later steps, for both signs of x.

| Step | Last input before it | Its answer | The next input | Its answer | The exact value rounded once |
|---|---|---|---|---|---|
| two numbers above x / 2 | 3A689767 (0.000887265836) | 39E89768 | 3A689768 | 39E8976A | 39E89768, 39E89769 |
| at least 1 | 3FC25932 (1.51834702) | 3F7FFFFF | 3FC25933 | 3F800000 | the same |
| above x itself | 401F2859 (2.48683763) | 401F2859 | 401F285A | 401F285B | the same |

The GPU takes the first of these steps one input before the exact value does. 4 of the 24 answers for positive x are not the exact value rounded once.

Each line has the word of x, the answers of CUDA 13.0 and of 13.5, and `last` at the last input before a step. The words were captured on a GB10 with V13.0.88 and V13.5.79 for `sm_121a`, each with subnormals kept and with `-ftz=true`;
all four captures are the same. The regular test compares 2^20 inputs, mostly each 4,097th word. The nearest one is 281 before the first of these steps, so it passes with each of them one input early or late.

```sh
python3 -IB tests/bessel_i1_steps/check.py            # this tree
python3 -IB tests/bessel_i1_steps/check.py PREFIX     # the include directory of an installed package
bash tests/bessel_i1_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `cyl_bessel_i1f` and `cyl_bessel_i1`, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and the function of 13.5. The controls are the expected words with the last
bit turned, and copies of the header in which each step comes one input early or late, or which round the exact value once at these inputs. Each has to be refused for exactly the answers that it changes.
