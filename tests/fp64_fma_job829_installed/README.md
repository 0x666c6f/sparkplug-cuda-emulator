# Installed FP64 four-argument FMA replay for GB10 job 829

GB10 gate 829 ran CUDA's four-argument `fma(a, b, c, mode)` on 1,472 finite
triples: signed zeros, midpoints between neighboring doubles, cancellation
and the subnormal boundary, in every rounding mode. It was built with CUDA
13.5.79 for `sm_121` with `--fmad=false --ftz=false` (`capture.cu`). The
driver version of that capture was not retained.

`golden.bin` is the original 35,328-byte device capture (SHA-256
`7c668948182ce100673fe6f1a4ce4765c5c11acb2ffd197c6dd0efd6ce63d5e1`). It holds
1,472 triples of little-endian binary64 words:

1. the fused result in the row's mode;
2. the fused result in the next mode, which is the wrong-rounding control;
3. `dadd(dmul(a, b, mode), c, mode)`, the split control.

Modes cycle nearest-even, toward zero, toward positive infinity and toward
negative infinity. `inputs.tsv` has the inputs only. `oracle.tsv` is a separate
frozen exact-rational reference for all three streams.

`run.sh` checks the frozen hashes, installs the emulator package and moves it
to a path with a space, then builds the consumer against it. It checks that
`rounding.h` and `libcuda_emulator_sim.a` come from the relocated package,
then installs and moves the consumer before running it. `compare.py` requires
every word of every stream to match the oracle. Against the fused words, the
next mode must change exactly 146, 139, 302 and 163 results (750 in all) and
the split arithmetic exactly 60, 48, 44 and 44 (196 in all). A final byte
comparison checks all 4,416 words against `golden.bin`.

From the repository root:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^fp64_fma_job829_installed$' --output-on-failure
