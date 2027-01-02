# GB10 FP32 subtraction at the signed flush-to-zero boundary

Gate 2148 recorded `sub.rn.f32` and `sub.rn.ftz.f32` on GB10 (SM 12.1)
with CUDA 13.5. Eight pairs straddle the smallest normal in both signs.
The TSV stores the operands, plain and FTZ result words, and three control
words per row. The controls omit operand flushing, omit result flushing,
or discard the negative-zero sign. These change two, two, and one result
respectively, with disjoint operand and result flush cases.

To reproduce the capture, compile `capture.cu` with
`nvcc -std=c++17 -O3 -arch=sm_121` and pass a file containing the first two
columns of `gb10.tsv`. The installed replay uses the repository translator
and relocated package headers and simulator archive.
