# Comparisons of two types by cuda::std, and classes of a double

`cuda::std::isgreater`, `isgreaterequal`, `isless`, `islessequal` and `islessgreater` take two numbers of different types, and a `float` beside a `double` or an `int` becomes a `double`. With `-ftz=true` a GB10 takes
a subnormal `float` for 0 before that. As a `double` it would be an ordinary number, so the emulator has to do it in the same order.

| Call with x = 2^-149, a `float` | Subnormals kept | `-ftz=true` |
|---|---|---|
| `isgreater(x, 0.0)`, `isgreater(x, 0)` | true | false |
| `islessgreater(x, 0.0)` | true | false |
| `islessequal(x, 0)` | false | true |
| `isless(x, 0x1p-149)` | false | true: the `double` stays |

`answers.txt` has a GB10's answers to the five and `isunordered` for 784 pairs each of seven pairs of types, and to `fpclassify`, `isnormal`, `isnan`, `isinf`, `isfinite` and `signbit` for 28 numbers of `double`, with
subnormals kept and with `-ftz=true`. The operands are in `operands.h`: zeros, subnormal numbers of both types, their neighbors, infinities, NaNs and whole numbers. The answers of the comparisons are bits, in hexadecimal.
CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) gave the same. `capture.cu` made them, and stops if a kernel leaves an answer out. All answers follow from the definition too, which `check.py` works out again.

```sh
python3 -IB tests/libcudacxx_mixed_compare/check.py /usr/local/cuda-13.5/include/cccl                # this tree
python3 -IB tests/libcudacxx_mixed_compare/check.py /usr/local/cuda-13.5/include/cccl BUILD CONFIG   # the package of a build, moved after its installation
nvcc -std=c++17 -arch=sm_121a -ftz=true tests/libcudacxx_mixed_compare/capture.cu -o capture && ./capture   # on a GPU: the lines of one mode, the bits not yet in hexadecimal
```

It takes the libcu++ of 13.0 as well. The controls are copies of `emu/include/cuda/std/__cmath/traits.h` with no flush, with one behind the cast, with one that takes a `double` along, and with 2^-126 as 0. Each has to be
refused for exactly the answers that it changes.

Not here: `std::fpclassify`, `std::isnormal`, `std::isgreater` and the others of the C++ library. nvcc refuses them in device code, and with `--expt-relaxed-constexpr` that of CUDA 13.5 makes a kernel without instructions of them,
so a GPU has no answer to compare with.
