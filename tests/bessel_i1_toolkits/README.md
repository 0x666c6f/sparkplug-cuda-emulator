# cyl_bessel_i1f where CUDA 13.0 and 13.5 first and last differ

The two CUDAs have different answers of `cyl_bessel_i1f(x)` for 1,452,732 positive x, and for the same x with the other sign. `points.txt` has a GB10's answers for 40 inputs: the first and the last of those with their neighbours, for both signs of x.

| Input | Which | CUDA 13.0 | CUDA 13.5 |
|---|---|---|---|
| 41015C38 (8.08501434) | the one before | 43D8A721 | 43D8A721 |
| 41015C39 (8.0850153) | the first that differs | 43D8A72F | 43D8A731 |
| 42B7CFFA (91.9062042) | the last that differs | 7F7FFC08 | 7F7FFC0B |
| 42B7CFFB (91.9062119) | the one behind | 7F7FFC8A | 7F7FFC8A |

Each line has the word of x, the answers of CUDA 13.0 and of 13.5, and `first` or `last` at those two. The words were captured on a GB10 with V13.0.88 and V13.5.79 for `sm_121a`, each with subnormals kept and with `-ftz=true`;
the two modes are the same. The regular test compares 2^20 inputs, mostly each 4,097th word, and has 339 of the positive ones that differ. It notices one CUDA's rule in the place of the other's everywhere, but not at these ends:
it passes with the other's rule for each x below 8.25, and for the last 1,000 words before 42B7CFFA.

```sh
python3 -IB tests/bessel_i1_toolkits/check.py            # this tree
python3 -IB tests/bessel_i1_toolkits/check.py PREFIX     # the include directory of an installed package
bash tests/bessel_i1_toolkits/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `cyl_bessel_i1f` and `cyl_bessel_i1`, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and the function of 13.5. The controls are the expected words with the last
bit turned, and copies of the header in which one CUDA has the other's answers at all of these inputs, or 13.5 has those of 13.0 at the first or at the last one alone. Each has to be refused for exactly the answers that it changes.
