# FP32 functions where they overflow, underflow or reach their last value

`points.txt` has a GB10's answers for 448 inputs around 48 steps, the four inputs on each side of each: where `expf` becomes infinity, subnormal or 0, where `tanhf` and `erff` become 1, and so on. The regular test compares
2^20 inputs, mostly each 4,097th word, so most of these steps lie between two of its inputs.

| Function | Last input before the step | Its answer | The next one, subnormals kept | With `-ftz=true` |
|---|---|---|---|---|
| `expf` | 42B17217 (88.72283) | 7F7FFF84 | 7F800000 | 7F800000 |
| `expf` | C2AEAC4F (-87.33654) | 00800026 | 007FFFE6 | 00000000 |
| `expf` | C2CFF1B4 (-103.97208) | 00000001, or 0 with `-ftz=true` | 00000000 | 00000000 |
| `exp10f` | 421A209A (38.53184) | 7F7FFFB4 | 7F800000 | 7F800000 |
| `sinhf`, `coshf` | 42B2D4FC (89.41599) | 7F7FFFED | 7F800000 | 7F800000 |
| `tanhf` | 41102CB3 (9.010913) | 3F7FFFFF | 3F800000 | 3F800000 |
| `erff` of CUDA 13.0 | 407A807E (3.914093) | 3F7FFFFF | 3F800000 | 3F800000 |
| `erff` of CUDA 13.5 | 407AA81B (3.916510) | 3F7FFFFF | 3F800000 | 3F800000 |
| `normcdff` | C14F3301 (-12.949952) | 0080003F | 007FFFD8 | 00000000 |
| `erfcxf` | C1161E5E (-9.382414) | 7F7FFFDD | 7F800000 | 7F800000 |
| `lgammaf` | 7C44AF8D (4.085e36) | 7F7FFFFE | 7F800000 | 7F800000 |
| `tgammaf` | 420C290F (35.040096) | 7F7FFF80 | 7F800000 | 7F800000 |

The others are the same steps for negative numbers, the step before 1 of `tanhf` and `erff`, `erff` and `erfinvf` at the least normal answer, and `tgammaf` near 0 and from -34 to -40.

Each line has the function, the word of x, the answers with subnormals kept and with `-ftz=true`, and `last` at the last input before a step. They were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for
`sm_121a`. Both give the same words but for `erff`, whose answers of 13.5 are under `erff_13_5`. The test builds with `CUDA_EMU_MATH_TOOLKIT=13000`, so that the names are 13.0's (by default they are 13.5's) and `erff_13_5` is `erf<13050>`. These steps are what the GPU computes, not always where the exact value rounded once would have them.

```sh
python3 -IB tests/range_steps/check.py            # this tree
python3 -IB tests/range_steps/check.py PREFIX     # the include directory of an installed package
bash tests/range_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name, without the f, and by that of `std` where there is one. The controls are the expected words with the last bit
turned, and copies of the header in which each step comes one input early or one input late. Each has to be refused for exactly the inputs that it changes: with subnormals kept 119 of the 1,080 answers, with `-ftz=true` 83.
