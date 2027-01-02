# GB10 FP32 multiply with signed flush-to-zero

Gate 2172 recorded explicit `mul.rn.f32` and `mul.rn.ftz.f32` on GB10
(SM 12.1) with CUDA 13.5. Six inputs multiply signed subnormal operands
by two, and two retained inputs multiply the signed minimum normal by
one half.

The TSV stores the operands, plain and FTZ result words, and results
from independently omitting operand flushing, omitting result flushing,
or discarding the negative-zero sign. These substitutions change four,
two, and four result words, respectively. The operand- and result-flush
substitutions affect disjoint rows.

Compile `capture.cu` with `nvcc -std=c++17 -O3 -arch=sm_121` and pass a
file containing the first two columns of the TSV to reproduce the native
capture. The named installed test uses the repository translator and
the relocated package's headers and simulator archive.
