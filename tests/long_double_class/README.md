# The class of a long double: `__signbitl`, `__finitel`, `__isinfl`, `__isnanl`

nvcc makes a `long double` a `double` in device code, so these four take a double. What they answer depends on the toolkit:

- **CUDA 13.0** gives the class of that double, 1 or 0: the sign bit, finite, infinite, NaN.
- **CUDA 13.5** widens the double to 128 bits and its functions read the low 64 bits of those as a double. For a normal number, an infinity or a NaN, these hold the last four bits of the fraction at the top and zeros below; for a subnormal, the bits that stand 49 or more places behind its first one. So no input is infinite or NaN, every input is finite, and the sign is a bit of the fraction.

The public names give 13.5's answers, and 13.0's with `CUDA_EMU_MATH_TOOLKIT=13000`; `cuda_emu_class_signbitl<13000>`, `<13050>` and the same of the other three give each toolkit's. The test builds both ways.

| Word | 13.0 sign, finite, inf, nan | 13.5 sign, finite, inf, nan | |
|---|---|---|---|
| 8000000000000000 | 1 1 0 0 | 0 1 0 0 | -0 |
| 7FF0000000000000 | 0 0 1 0 | 0 1 0 0 | infinity |
| 7FFFFFFFFFFFFFFF | 0 0 0 1 | 1 1 0 0 | a NaN with its last bits set |
| 3FF0000000000008 | 0 1 0 0 | 1 1 0 0 | fourth-last bit of the fraction |
| 0008000000000004 | 0 1 0 0 | 1 1 0 0 | a subnormal with a bit 49 places behind its first |

`words.txt` has 36 words (zeros, subnormal and normal ends, 1, the largest, infinities, quiet and signaling NaNs, both signs, and words that test the low half's edges) with a GB10's answers, captured with `capture.cu` for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, which give the same. glibc's `__isinfl` gives -1 for minus infinity; CUDA gives 1.

```sh
python3 -IB tests/long_double_class/check.py            # this tree
python3 -IB tests/long_double_class/check.py PREFIX     # the include directory of an installed package
bash tests/long_double_class/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes and asks the four names of both toolkits: 288 answers. The controls are the answers turned, and copies of the header that read 13.5 as 13.0, take three bits of the fraction to the top in the place of four, shift a subnormal one bit less, or give glibc's -1. Each is refused for exactly the answers that it changes.
