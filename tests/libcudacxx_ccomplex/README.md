# `<cuda/std/ccomplex>` in a kernel

`ccomplex.cu` includes `<cuda/std/ccomplex>` and computes, for 2,048 pairs of `complex<float>`, `z + w`, `z - w`, `z * w`, `conj(z)`, `proj(z)`, `z * c` and `c + z` with a scalar, `-z`, `==`, `!=`, `real` and `imag`, and `*` and `+` of the same numbers as `complex<double>`.

- **Numbers:** signed zeros, the subnormals at both ends, ±2^63, 2^-24 and 2^-65, and random numbers from 2^-27 to 2^28. None is infinite or NaN and no result overflows, so no operator of floats gives a NaN.
- **GB10:** gate 2403, twice the same, every bit. **Python:** every word is also held to IEEE 754: `complex<float>` multiplies as (fl(ac) - fl(bd), fl(ad) + fl(bc)), each rounded to float, as libcu++ writes it; nvcc does not fuse these.
- **Not here:** a NaN that an operator gives is the host's in the emulator (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01, unsupported). `/` and `norm` of `complex<float>` round a product and a sum once on a GB10 and twice here, in 46 and 29 of 1,024 random rows (docs/CCCL.md). `abs`, `arg`, `exp`, `log`, `sqrt`, `polar` and `pow` call the host's mathematical functions inside libcu++ (EMU-LCX-COMPLEX-MATH-BITS-01).
- **Control:** `-DFAULT_CONJ` writes `0 - b` for the imaginary part of the conjugate, which loses the sign of a zero, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a ccomplex.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_ccomplex_replay` holds the answers to gb10.txt, `libcudacxx_ccomplex_faults` builds the program with each of -DFAULT_CONJ and requires that each misses them,
and `libcudacxx_ccomplex_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
