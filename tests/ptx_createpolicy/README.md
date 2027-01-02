# `createpolicy` against a GB10

[policy.cu](policy.cu) makes every createpolicy form, for 65,536 drawn and boundary operands, and gives each word to a
load with a cache hint. It also makes 47 literal-operand words at four addresses, outside the 2,568 totals whose word depends on the
compilation. A GB10 ran it unchanged (gpuq gate 2525, twice, `gb10.json`). [compiled.tsv](compiled.tsv) holds
the GB10's words for 2,868 totals in 13 builds (gpuq gate 2519), which show that dependence. [check.py](check.py) checks the emulator against that output and against
[oracle.py](oracle.py), an independent model, and checks the faults and refusals that must show.
[docs/PTX_CREATEPOLICY.md](../../docs/PTX_CREATEPOLICY.md) has the rules and the exhaustive captures behind them.

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a policy.cu -o policy && ./policy && sha256sum policy.bin
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DMUTANT policy.cu -o mutant && ./mutant
./policy band   # a register total of 0x100001: 1c10002000000000 (./policy band 0x100002: class 2)
./policy literal  # a literal total of 0x100001 under -O3: 1c20002000000000
./policy word   # a load with 0x18e0000000000000: an illegal instruction
```
