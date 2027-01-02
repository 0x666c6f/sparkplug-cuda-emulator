# rnorm of a vector of doubles

`rnorm(int dim, const double* p)` gives the GB10's sequence for the reciprocal of the length of a vector of doubles, the same in CUDA 13.0 and 13.5 and with or without `-ftz=true`. Before, the call did not compile: the emulator had only `rnormf`.

- `m`, the largest `|p[i]|`, by a chain of max (as `fmax`), `p[0]` read whatever `dim` is; a scale of about `1/m` from the high word of `m`.
- The sum in fmas of the scaled squares, the first of the largest left out and added last, as the float `normf` does.
- `1/sqrt` by rsqrt.approx.f64 refined once (its special cases: an infinity for a sum of 0, a subnormal scaled by 2^54), times the scale; 0 for an infinite `m`.

## Evidence

- `capture.cu` built with `-DFN=rnorm` for `sm_121a` by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`, run on a GB10 (gpuq job 3046): all four give the same words.
- `edges.txt`: 11,321 vectors with the GB10's answer: `dim` from -3 to 40 of counting numbers, zeros, -2s, subnormals and DBL_MAX; each special word (zeros, subnormals, DBL_MAX, infinities, NaNs with payloads, both signs) first and last among ones and in pairs; vectors of one scale for every seventh exponent; random vectors and random words.
- `families.txt`: the sha256 of the GB10's answers for 3 families of `words.h` (any words; one scale from 2^-600 to 2^600 with both signs; repeated largest values), 16 chunks of 2^18 vectors each, `dim` from -2 to 40. The relocated CTest replay checks the first chunk of each family in Debug and all 16 chunks per family in Release, with CUDA 13.0 and 13.5 selected separately and with both flush modes.

```sh
python3 -IB tests/rnorm_fp64/check.py            # this tree
python3 -IB tests/rnorm_fp64/check.py PREFIX     # the include directory of an installed package
ctest --test-dir BUILD -V -R '^rnorm_fp64_installed$'  # configure with CUDA_EMULATOR_FIXTURES=ON
```

The verifier rejects the one-ULP control in both builds. Release also halves the final reciprocal scale while keeping the scaled sum of squares unchanged.
