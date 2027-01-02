# expm1f where it first is -1, and where it first is infinity

`expm1f(x)` is e^x - 1, which goes to -1 for x below 0. Rounded once it would be -1 from about -25 ln 2 = -17.329 on. The GPU works out 2^n * (e^r - 1) + (2^n - 1) with n = x / ln 2 rounded to a whole number, and the last
bracket is -1 already for n = -25. So its answer is -1 from -24.5 ln 2 = -16.982 on, 181,704 inputs earlier.

| x | `expm1f(x)` | |
|---|---|---|
| C181D72E | BF7FFFFF | -16.230068: the first input with the number just above -1 |
| C187DB5A | BF7FFFFF | -16.982105: the last one |
| C187DB5B | BF800000 | -16.982107: -1 from here on |
| C18AA122 | BF800000 | -17.328678: e^x - 1 rounded once is still BF7FFFFF |
| C18AA123 | BF800000 | -17.32868: rounded once -1 too |
| FF800000 | BF800000 | -infinity |
| 42B17217 | 7F7FFF84 | 88.72283: the last finite answer |
| 42B17218 | 7F800000 | 88.72284: infinity from here on, as e^x - 1 rounded once |

`numbers.txt` has 130 inputs with a GB10's answers: the word of x, the answer, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) compute `expm1f` in two ways, but here they give the same, with subnormals kept and with
`-ftz=true`. The inputs are both sides of the last nine steps of the answer before -1, 17 around the first -1, those where e^x - 1 rounded once becomes -1, those near -25.5 ln 2 and -88.7 where the two methods
change, and some far below. For the overflow they are 17 around the first infinity, and 14 before and behind it, up to infinity.

The answers are a GB10's: `tests/fast_math/golden.txt` and `accurate-13.5.txt` have digests of its `expm1f` for all 2^32 inputs in both modes. The emulator gives all four, and this table is out of these. The regular test
compares 2^20 inputs. The last one before the first -1 is 927 inputs away from it, and the next one 3,170 behind it, so it passes with a -1 that comes 900 inputs early or 3,000 late. Its inputs next to the first
infinity are 1,860 before it and 2,237 behind it, so it passes with an overflow that comes 1,859 inputs early.

The mark is `exact` where the answer is e^x - 1 rounded once: 111 inputs, which can be checked without a GPU. It is `gb10` for the other 19, from C187DB5B to C18AA122.

```sh
python3 -IB tests/expm1_steps/check.py            # this tree
python3 -IB tests/expm1_steps/check.py PREFIX     # the include directory of an installed package
bash tests/expm1_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `expm1f`, `expm1` and `std::expm1`, which are those of 13.0 with `CUDA_EMU_MATH_TOOLKIT=13000`, which the build sets (by default the names are 13.5's), and `Device<...>::expm1<13050>`. The controls are the expected words with
the last bit turned, and copies of the header with -1 one or 900 inputs early, one or 3,000 late, for -infinity alone, with e^x - 1 rounded once, or with infinity one or 1,859 inputs early or 2,237 late. Each has to be refused for exactly the inputs that it changes.
