# Installed FP64 to uint64 replay of the smallest subnormal in every rounding mode

`__double2ull_rd`, `_ru`, `_rn` and `_rz` of 0x0000000000000001 (2^-1074), the smallest positive FP64 subnormal and the
representable neighbour of zero. The package is installed and moved to another path first. Every word is compared at its
full 64-bit width.

| Mode | Word | Evidence |
|---|---|---|
| rd | 0000000000000000 | GB10 rounding column |
| ru | 0000000000000001 | GB10 rounding column; also a GB10 pair in `double2ull_job1160_installed` and `_job1220_installed` |
| rn | 0000000000000000 | GB10 rounding column |
| rz | 0000000000000000 | GB10 rounding column |

The row label `gb10-rounding-column-1` names the evidence type and its index. The words are entry 1 of the GB10 answers
for `__double2ull_{rd,ru,rn,rz}` over the inputs of `tests/rounding`. Those answer columns hash to the GB10 digests in
`tests/rounding/golden.txt`, and their input 1 is edge 1 of `calls.h`, the same word.

Before this fixture, no installed replay checked the rz word of this input. Two controls have to be refused:

- `--ru-for-rz` rounds the rz word upward, a wrong rounding direction. It must give 1 in place of 0 in the rz word only.
  Rounding down or to nearest in place of rz would be invisible here, because they give the same 0.
- `--flushed-operand` converts +0 in place of the subnormal, an operand flush to zero. It must give 0 in place of 1 in the
  ru word only.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^double2ull_min_subnormal_modes_installed$' --output-on-failure
