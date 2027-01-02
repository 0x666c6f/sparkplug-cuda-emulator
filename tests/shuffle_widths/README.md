# Shuffles in parts of a warp, for every type and any operand

`__shfl_sync`, `__shfl_xor_sync`, `__shfl_up_sync` and `__shfl_down_sync` in unchanged source with `-include nvcc.h`: CUDA's 12 types, widths 1 to 32, and operands from `INT_MIN` to `INT_MAX`, the same for all lanes or one for each. All lanes take part, so every answer is defined.

[partial_shuffles](../partial_shuffles/README.md) has masks and lanes that have ended, for four types. It has operands far outside of a part at width 32 only.

| File | What it has |
|---|---|
| `index.cu`, `partner.cu`, `main.cpp` | one source for nvcc and g++: 55,296 answers of `__shfl_sync`, and 221,184 of the other three |
| `index-gb10.xz`, `partner-gb10.xz` | what a GB10 gave (`sm_121`, 30 December 2026), the same in two runs |
| `*-wrong-width.xz` | the control on the same GB10: the next width, and 16 in the place of 32 |
| `check.py` | the rule of PTX, the emulator from an installed and moved package, the control and six faults |

**Scattered lanes** are in [scattered](scattered/check.py): the 1,091 cases of partial_shuffles that have a scattered mask and a width below 32, for all 12 types. 345,948 answers, and 72,996 places of lanes that do not call or have ended, which must stay as they were. `gb10.txt` has a digest for each type of what the same GB10 gave, and of a wrong width: another one with which every lane still reads one that calls, which 931 of the cases have. Three faults, a mask or a width that is left out, must be noticed.

**The rule, as the GB10 has it:** the low five bits of an operand count, so a negative one is no error. An index is taken modulo the width, in the part of the lane that asks. Up, down and xor leave a lane its own value where they lead out of the part, but an xor to a lane below the part does read it.

**Run on the CPU alone:** the race check, CUDA's classes of FP16 and BF16, the four orders of the lanes and the faults. A GPU has none of them.

```sh
ctest --test-dir build -R '^shuffle_widths_' --output-on-failure --no-tests=error
cd tests/shuffle_widths && nvcc -x cu -std=c++17 -O3 -arch=sm_121 '-DKERNEL="partner.cu"' main.cpp -o partner && ./partner | cmp - <(xz -dc partner-gb10.xz)
cd scattered && nvcc -x cu -std=c++17 -O3 -arch=sm_121 main.cpp -o shuffles && python3 -IB cases.py cases.bin && ./shuffles cases.bin > out.bin && python3 -IB check.py --judge out.bin
```
