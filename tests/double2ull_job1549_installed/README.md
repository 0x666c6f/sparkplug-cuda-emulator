# GB10 FP64 to uint64 across the saturation boundary

The relocated package replay checks twelve FP64 inputs in round-down,
round-up, nearest-even, and toward-zero order. Each row has four unsigned
words and four signed control words. Gate 1549 supplied the five rows tagged
`gb10-direct`. The seven remaining inputs are authenticated by the existing
GB10 column digests in `tests/rounding/golden.txt`.

The direct 320-byte little-endian capture SHA-256 is
`e2a1060ae199641991e88b4f135c8bd8484890a58284aca3ed306e2679ddde39`.
The combined 768-byte capture SHA-256 is
`039ce38a2b27b81a1b93d7d3949d516e0321a1b7bd0ed0ec6a5efa23ae2c2e7b`.
For a direct GB10 capture, take column two of the rows tagged `gb10-direct`
into `inputs.tsv`, compile with `nvcc -arch=sm_121a -O2 --ftz=false capture.cu -o capture`,
and run `./capture inputs.tsv direct-gb10.bin`.

The last in-range FP64 input converts to `fffffffffffff800`. Exactly 2^64
and its first two successors convert to `ffffffffffffffff` in all four
modes. Signed conversion changes nine words per mode.
