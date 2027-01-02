# GB10 FP32 to uint64 across negative fractional boundaries

The installed replay checks twelve FP32 words around −0.5, −1, and −1.5,
including a positive control. Eight inputs are authenticated by the
full GB10 column digests in `tests/rounding/golden.txt`. Gate 1519 directly
captured the four inputs tagged `gb10-direct`. Each row contains four
unsigned and four signed reference words, ordered down, up, nearest-even,
and toward-zero.

The direct 256-byte little-endian capture SHA-256 is
`252662114a194255f1dbfae46ab82315cb78cb94e3783034464339a16ec0b098`.
The combined 768-byte capture SHA-256 is
`2bc0cc80fcfa930e5133964106892d2fb8d7fbb8999f387e1af801d9eb8f0a81`.
To reproduce the direct capture on GB10, take column two of the rows tagged
`gb10-direct` into `inputs.tsv`, compile with
`nvcc -arch=sm_121a -O2 --ftz=false capture.cu -o capture`, and run
`./capture inputs.tsv direct-gb10.bin`.

Signed substitution changes 11 down, 6 up, 9 nearest-even, and 6 toward-zero
results. The replay compares all 96 raw words, including signed controls.
