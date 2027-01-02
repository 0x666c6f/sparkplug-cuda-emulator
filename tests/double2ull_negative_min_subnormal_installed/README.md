# Installed FP64 to uint64 replay of the smallest negative subnormal: lower saturation against signed round-down

`__double2ull_rd`, `_ru`, `_rn` and `_rz` of 0x8000000000000001 (−2^-1074). The package is installed and moved to another
path first. Every word is compared at its full 64-bit width. The unsigned conversion saturates to 0 in every mode.

| Word | Value | Evidence |
|---|---|---|
| `__double2ull_rd`, `_ru`, `_rn`, `_rz` (`words.tsv`) | 0000000000000000 | GB10 rounding columns, digest-backed |
| `__double2ll_rd` (`signed.tsv`) | ffffffffffffffff | direct GB10 pair gb10-695, as in `double2ll_job1172_installed`; the digest-backed column agrees |
| `__double2ll_ru` (`signed.tsv`) | 0000000000000000 | the same direct pair |

Label `gb10-rounding-column-33`: the words are entry 33 of the GB10 answers for `__double2ull_{rd,ru,rn,rz}` over the
inputs of `tests/rounding`. Those columns hash to the GB10 digests in `tests/rounding/golden.txt`, and input 33 is edge64(33),
the same word. No raw GB10 word of the unsigned conversion at this input is retained.

Control `--signed` converts with `__double2ll_*`. It must equal the direct signed rd and ru words, and it must differ from the
unsigned words in exactly one word: rd, where round-down gives −1 and the unsigned lower end gives 0. The same word also
rejects an unsigned conversion that rounds down to −1 and wraps instead of saturating.

In ru, rn and rz, the signed and unsigned conversions both give 0 here. Those three modes have no contrast at this input,
so only rd tells the two lower ends apart.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^double2ull_negative_min_subnormal_installed$' --output-on-failure
