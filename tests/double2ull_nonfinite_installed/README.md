# Installed FP64 to uint64 replay of infinities and NaNs

`__double2ull_rd`, `_ru`, `_rn` and `_rz` of +inf, -inf, four quiet NaNs (both signs, three payloads) and +0, from an
installed package moved to another path. No other installed double2ull replay has a non-finite input.

Every word is a GB10 answer from the `tests/rounding` columns of `__double2ull_*` and `__double2ll_*`. Those columns are
16,384 words each, and their SHA-256 equal the GB10 digests in `tests/rounding/golden.txt`. The label of each row names
the index of its input in that test (`gb10-rounding-<index>`). `words.tsv` stores the input, the four unsigned words and
the four signed words.

| Input | `__double2ull_*`, all four modes | `__double2ll_*` |
|---|---|---|
| +inf | ffffffffffffffff | 7fffffffffffffff |
| -inf | 0000000000000000 | 8000000000000000 |
| quiet NaN, either sign | 8000000000000000 | 8000000000000000 |

The replay checks all 28 unsigned words. Converting with `__double2ll_*` instead has to differ in exactly the two
infinities in each mode. Replacing a NaN result with 0 has to differ in exactly the four NaNs in each mode. No signaling
NaN is among the retained inputs, so this fixture has none.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^double2ull_nonfinite_installed$' --output-on-failure
