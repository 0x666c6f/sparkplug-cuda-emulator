# `cuda::saturating_overflow_cast` of `<cuda/numeric>` in a kernel, with the answers of a GB10

`cast.cu` takes, in a kernel, 158 rows: each of the 8 integer types of 8 to 64 bits, signed and unsigned, holding each value near a limit of any of them (min−1, min, min+1, max−1, max, max+1, and −2 to 2) that it can hold. It casts each row with `cuda::saturating_overflow_cast` to all 8 types: 64 pairs of source and target.

- **Expected results:** the value where it fits, else the nearest limit of the target type, with `overflow` set. `check.py` holds every word to that rule.
- **Signatures, checked at compile time:** the result is `cuda::overflow_result<To>` with `value` of type `To` and `overflow` of type `bool`, the call is `noexcept`, and it works in a constant expression.
- **GB10:** gpuq gate jobs 3486 and 3488 gave the same answers, every bit. `gb10.txt` has their SHA-256 and that of the inputs.
- **Control:** `-DFAULT_WRAP` casts with `static_cast` and no overflow flag, which wraps, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121 cast.cu` (as gb10-probe builds it), `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

Not here: the other functions of `<cuda/numeric>` without a test, `div_overflow`, `saturating_sub_overflow` and `saturating_div_overflow`.

CTest, through `tests/libcudacxx_replay.py` by the steps of docs/CCCL.md:

- `libcudacxx_cuda_saturating_cast_replay` holds the answers to gb10.txt.
- `libcudacxx_cuda_saturating_cast_faults` requires `-DFAULT_WRAP` to miss.
- `libcudacxx_cuda_saturating_cast_installed` does what replay does from the package of a build that was moved.

They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, as hosted CI does.
