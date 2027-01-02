# Texture reads as inline PTX

[docs/INLINE_PTX.md](../../docs/INLINE_PTX.md#texture-reads) says what the translator takes. `check.py` has four parts:

| Part | What it holds |
|---|---|
| `reads` | [reads.cu](reads.cu): the first 900 cases of [the C++ texture test](../texture/README.md), 384 reads each, in seven ways: `.v4.f32` with and without the predicate, into registers of whole numbers too, `.v4.u32`, `.v4.s32`, `.v4.f16`, `.v2.f16x2`, and with a value to compare. [make.py](make.py) writes the statements. 38,707,200 bytes equal to a GB10, in three orders of the blocks |
| `faults` | Five changes that must show |
| `stops` | Two reads by a name that does not fit the array, and one of a texture that does not live |
| `statements` | [statements.txt](statements.txt): the 1,105 `tex`, `tld4` and `txq` that `ptxas` 13.5 takes for an `sm_121a`, by geometry, type, level, predicate, offset and compare, with the kinds of their operands (a capital letter is written). `+` is taken by the translator, `-` refused |

One GB10 (`sm_121a`, CUDA 13.5) gave the digest in `check.py` on 29 December 2026, twice the same:

```sh
python3 -IB make.py > reads.inc
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a reads.cu -o reads -lcuda && ./reads reads.out && sha256sum reads.out
```

Offsets and `.s32` coordinates are in [tests/ptx_texture_forms](../ptx_texture_forms/README.md). What else was seen on it, and is not there yet: `txq` with a texture object answers 0 to each question, as it takes the address of a `.texref`.
