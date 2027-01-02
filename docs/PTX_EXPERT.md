# Replay the original batch MXFP4 expert kernel

The test includes the complete pinned K08 translation unit and launches
its original `k_expert_batch_mxfp4` device entry point. The harness
provides inputs, launches the kernel and saves the outputs. The original
host entry point also compiles. The test checks the kernel directly
because the model server and scheduling code are outside this fixture.

The kernel unpacks E2M1 weight codes, converts the stored scale codes,
exchanges input across lanes, and accumulates FP16 matrix products in
FP32. The original code stages data in shared memory and divides work
between blocks with an atomic queue. Exercise all output rows with two
experts and an input width of 768. Three launch shapes use one, four
and five blocks. Route groups include full groups of eight and partial
groups. Each shape also checks the scratch writes that initialize the
following stage.

| Rows | Top routes | Blocks | Active routes | Matrix items |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 1 | 4 | 128 |
| 13 | 2 | 4 | 23 | 256 |
| 9 | 3 | 5 | 23 | 256 |

Use both fixed seeds. The constant case produces 16 exactly after the
clamp and square. The two other cases vary FP16 signs and mantissas and
cover every 4-bit weight code. Inactive rows retain their original
sentinel and both output buffers have checked guards. The output
includes all 233,568 FP16 words, 43,824 FP32 words, and six 32-bit queue
words per seed. The CTest replays both cache settings on three CPU block
orders. The negative control swaps the first two input registers of one
matrix operation after preprocessing. It must change the output hash
while keeping the original input intact.

The [reference manifest](../tests/ptx_expert/gold.json) records the
pinned source and both input and output digests. CUDA 13.5.79 on GB10
produced the same results across the selected cache and assembler
settings. This tests the observable arithmetic and memory effects of
the original code. It does not measure cache residency or timing.

## Verify the emulator

Configure with the same pinned fixture directory used for the other
inline PTX production tests.

```sh
cmake -S . -B build -DCUDA_EMULATOR_FIXTURES=ON \
  -DCUDA_EMULATOR_PTX_FIXTURE="$FIXTURE"
cmake --build build --target cuda_emulator_sim
ctest --test-dir build -R '^inline_ptx_expert_' --output-on-failure
```

## Repeat the GB10 reference

Use the pinned fixture in the manifest and CUDA 13.5.79. From the
repository root, build the test with these settings. Run each executable
twice in separate empty folders on a GB10, with no arguments and with
`--holdout`. Compare the four file digests with the manifest.
Use the normal GPU queue if the device is shared.

```sh
set -eu
for pair in 0:0 0:3 2:3; do
  cache="${pair%:*}"
  level="${pair#*:}"
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
    "-DSPK_L2HINT_K06=$cache" "-Xptxas=-O$level" \
    -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections \
    -I"$FIXTURE/kernels" -I"$FIXTURE/include" tests/ptx_expert/expert.cu \
    -o "expert-$cache-$level"
done
```
