# Installed FP64 reciprocal nearest-even and toward-zero replay

GB10 gpuq jobs 4084 and 4085 ran `__drcp_rn` and `__drcp_rz` on the 195
inputs of job 905 (`tests/drcp_job905_installed`, which holds `__drcp_ru`
and `__drcp_rd`). The two runs were byte-identical. The probe (`capture.cu`)
was built with CUDA 13.5.79 for `sm_121` with `--fmad=false --ftz=false`, and
ran on driver 580.196.11.

`golden.bin` is the 3,120-byte capture (SHA-256
`51f4a5e59ee80cc900fe425ae19e00538e139e15fc0ab8ae09f4abb5bb82cf7e`). It holds
two little-endian binary64 words per row, nearest-even first and toward-zero
second. `words.tsv` carries the same words as independent exact-rational
expectations. The inputs cover powers of two and neighboring encodings, the
transition to subnormal reciprocals, overflow boundaries, and the anchors
±0, ±inf and 1.0.

The test compares both intrinsics to the raw capture. Substituting
toward-zero for nearest-even must change exactly 68 results: 36 at the
overflow boundary (±inf against ±DBL_MAX), 14 subnormal and 18 normal.
The toward-zero words also equal job 905's round-down words for positive
inputs and its round-up words for negative ones.

From the repository root:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build
    ctest --test-dir build -R '^drcp_rn_rz_job4084_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
