# cyl_bessel_i0 and cyl_bessel_i1 of a double

The public double overloads use the GB10 operation sequence emitted by CUDA 13.5 for `sm_121a`; they do not call the host C library or a table of captured answers. The sequence has a power series near zero and an asymptotic path elsewhere. The latter uses `exp(|x|/2)`, the approximate reciprocal and root refined by FP64 FMAs, and the polynomial in PTX register order. I0 is even; I1 takes the sign of its input, including a NaN's sign.

## GB10 evidence

- `capture.cu` was built for `sm_121a` with CUDA 13.5 (V13.5.79), without and with `-ftz=true`, and run through `gpuq` gate jobs 2583 and 2595. Each captured 4,182 input words: signed zeros, subnormals, normals, large finite values, infinities, NaNs with payloads, and 4,096 deterministic random words.
- `gb10.txt` and `gb10-ftz.txt` contain input, I0 and I1 raw words. The two captures are byte-identical (SHA-256 `993876d53fbfb84e8b8b9c4b9e0247d41d63915a13152dd89589b628db4a4cf2`).
- `check.cpp` calls the public overloads and compares every word. `check.py` builds Debug and Release, with subnormals kept and with `CUDA_EMU_FTZ`.

## Faults and installed package

`check.py faults` first flips the last bit of every expected word, then applies one-ulp mutations to each public double overload. Every fault must be refused. `installed.sh` installs the package, moves it, and repeats the replay using only the installed headers.

```sh
python3 -IB tests/cyl_bessel_i_fp64/check.py replay
python3 -IB tests/cyl_bessel_i_fp64/check.py faults
bash tests/cyl_bessel_i_fp64/installed.sh BUILD CONFIG
```

The fixture registers `cyl_bessel_i_fp64_replay`, `cyl_bessel_i_fp64_faults`, and `cyl_bessel_i_fp64_installed` literally in `tests.cmake`.
