# `cuda::saturating_sub_overflow` of `<cuda/numeric>` in a kernel, with the answers of a GB10

`sub.cu` subtracts in a kernel, for 772 rows: each of the 8 integer types of 8 to 64 bits, signed and unsigned, with both operands at and beside its limits, around 0 and around the middle of its range (every pair of those values). It calls both forms: `overflow_result<T> saturating_sub_overflow(T, T)` and `bool saturating_sub_overflow(T&, T, T)`.

- **Expected results:** `x - y` where it fits. Otherwise `overflow` is set and the value is the minimum of a signed type when `y > 0`, its maximum when `y < 0`, and 0 for an unsigned type. Both forms give the same, and `check.py` holds every word to that rule.
- **Signatures, checked at compile time:** the result types of both forms, `noexcept`, and use in a constant expression at the limits of `int8_t` and `uint8_t`.
- **GB10:** gpuq gate jobs 3536 and 3537 gave the same answers, every bit. `gb10.txt` has their SHA-256 and that of the inputs.
- **Control:** `-DFAULT_WRAP` uses `cuda::sub_overflow`, which sets the same flag but wraps instead of saturating, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121 sub.cu` (as gb10-probe builds it), `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

Not here: `saturating_div_overflow`, and mixed operand types, which the function does not take (both operands are `T`).

CTest, through `tests/libcudacxx_replay.py` by the steps of docs/CCCL.md:

- `libcudacxx_cuda_saturating_sub_replay` holds the answers to gb10.txt.
- `libcudacxx_cuda_saturating_sub_faults` requires `-DFAULT_WRAP` to miss.
- `libcudacxx_cuda_saturating_sub_installed` does what replay does from the package of a build that was moved.

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, as hosted CI does.
