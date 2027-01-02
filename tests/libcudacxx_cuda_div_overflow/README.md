# `cuda::div_overflow` of `<cuda/numeric>` in a kernel, with the answers of a GB10

`div.cu` divides in a kernel, for 2,592 rows: the 36 pairs of operand types among `int8_t`, `uint8_t`, `int32_t`, `uint32_t`, `int64_t` and `uint64_t`, each operand at and beside its limits, −2 to 3 and 7 (never a divisor of 0). Each row goes to 9 results: the default result type (the common type), 7 given ones (`int8_t` to `uint64_t`), and `bool div_overflow(int32_t&, l, r)`, which writes the value to a reference.

- **Expected results:** the quotient truncated toward zero, as the result type wraps it, with `overflow` set where it does not fit. `check.py` holds every word to the rules of `cuda/__numeric/div_overflow.h`, among them two of its own:
  - With one operand unsigned, the other negative, and an unsigned result, `overflow` is set whenever `l` is not 0, also when the quotient is 0.
  - There the value is the quotient negated in the unsigned type of `|l| / |r|`, then cast. So `int8_t{-128} / uint32_t{1}` to `uint64_t` is 0xffffff80.
- **Signatures, checked at compile time:** the result types, the default `common_type_t<L, R>` (`int` for `int8_t` and `uint8_t`, `uint32_t` for `int32_t` and `uint32_t`), the `bool` form, `noexcept`, and use in a constant expression.
- **GB10:** gpuq gate jobs 3513 and 3514 gave the same answers, every bit. `gb10.txt` has their SHA-256 and that of the inputs.
- **Control:** `-DFAULT_NAIVE` divides with C++'s `/` in the common type and checks the range after, which is wrong where the signs are mixed, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121 div.cu` (as gb10-probe builds it), `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest, through `tests/libcudacxx_replay.py` by the steps of docs/CCCL.md:

- `libcudacxx_cuda_div_overflow_replay` holds the answers to gb10.txt.
- `libcudacxx_cuda_div_overflow_faults` requires `-DFAULT_NAIVE` to miss.
- `libcudacxx_cuda_div_overflow_installed` does what replay does from the package of a build that was moved.

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, as hosted CI does.
