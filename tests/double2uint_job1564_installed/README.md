# GB10 FP64 to uint32 at negative fractional boundaries

The installed replay checks twelve FP64 inputs around negative halfway values
and the signed 32-bit lower limit. Eleven negative inputs clamp to zero.
Each row contains four unsigned and four signed reference words, ordered
round-down, round-up, nearest-even, and toward-zero.

Five rows tagged `gb10-direct` were captured by gate 1564. Seven remaining
rows are authenticated by the GB10 column digests in `tests/rounding/golden.txt`.
The direct 160-byte little-endian capture SHA-256 is
`b9f0c46fa46a543403b1fe2c0bf7b2406d8afb8b6bdc364c3410c0e2d0db990b`.
The combined 384-byte capture SHA-256 is
`7d398cfcc2b09047223b96daec9c645b785174bd504d5e761e2321edfac144f0`.
To reproduce the direct GB10 capture, take column two of the rows tagged
`gb10-direct` into `inputs.tsv`, compile with
`nvcc -arch=sm_121a -O2 --ftz=false capture.cu -o capture`, and run
`./capture inputs.tsv direct-gb10.bin`.

Signed substitution changes 11 down, 7 up, 9 nearest-even and 7 toward-zero
results. The replay verifies all 96 raw words, including signed controls.
