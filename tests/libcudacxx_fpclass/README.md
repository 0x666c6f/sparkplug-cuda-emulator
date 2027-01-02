# Classes, signs and comparisons of a float by cuda::std

With `-ftz=true` a GB10 takes a subnormal float for 0 in `cuda::std::fpclassify` and in `isgreater`, `isgreaterequal`, `isless`, `islessequal` and `islessgreater`. For g++ libcu++ asks the compiler's builtins or
the C++ library, which see the subnormal number. Two headers in front of libcu++'s, `emu/include/cuda/std/__cmath/fpclassify.h` and `traits.h`, give the GB10's answers with `CUDA_EMU_FTZ`.

| x | `fpclassify` | with `-ftz=true` | `signbit` | |
|---|---|---|---|---|
| 80000000 | `FP_ZERO` | `FP_ZERO` | 1 | -0 |
| 00000001 | `FP_SUBNORMAL` | `FP_ZERO` | 0 | |
| 807FFFFF | `FP_SUBNORMAL` | `FP_ZERO` | 1 | the sign stays |
| 00800000 | `FP_NORMAL` | `FP_NORMAL` | 0 | 2^-126 |
| FF800001 | `FP_NAN` | `FP_NAN` | 1 | a signaling NaN with a sign |

`isgreater(1e-45f, 0.0f)` is true, and false with `-ftz=true`. A constant expression keeps `FP_SUBNORMAL` in both modes: nvcc works it out before the GPU has a part in it.

`words.txt` has 95 words out of 4,030 that were asked on a GB10: the word, the 48 answers with subnormals kept, and those with `-ftz=true`. The 48 are `fpclassify` (0 NaN, 1 infinite, 2 zero, 3 subnormal, 4 normal),
`isnormal`, `isnan`, `isinf`, `isfinite`, `signbit`, and then the five comparisons and `isunordered` with each of 0, -0, 1, 80000001, 7FFFFF, 800000 and 7FC00000. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79)
give the same. All answers follow from the bits too, which `check.py` works out again.

```sh
python3 -IB tests/libcudacxx_fpclass/check.py /usr/local/cuda-13.5/include/cccl                # this tree
python3 -IB tests/libcudacxx_fpclass/check.py /usr/local/cuda-13.5/include/cccl BUILD CONFIG   # the package of a build, moved after its installation
```

It takes the libcu++ of 13.0 as well. The controls are the expected answers with the last bit turned, x < 0 for `signbit`, and copies of the two headers with another rule. Refused for exactly the answers that
the definition changes are x < 0, the builtins without the two headers, and a subnormal number as a normal one.

`double`, and a `float` beside a `double` or a whole number, are in [another test](../libcudacxx_mixed_compare/README.md). Not here: a plain `x > y` in a kernel, which the host's compiler compares and which keeps subnormal numbers.
